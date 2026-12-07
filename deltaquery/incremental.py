"""Incremental search on top of an existing RAG pipeline, without DeltaQuery's planner or LLM.

Your app already turns a question into search queries (by hand, with templates, or with a
query-decomposition step). Pass those queries here instead of calling your search engine:

    search = ExternalRetriever("docs", my_search, data_version="index-2026-12-01")
    inc = IncrementalSearch([search], policy)
    r1 = await inc.search(["AWS disaster recovery", "Azure disaster recovery"],
                          principal="alice", scope="docs")
    r2 = await inc.search(["AWS disaster recovery", "GCP disaster recovery"],
                          principal="alice", scope="docs")
    r2.searches_run  # 1: only the GCP query reached the engine

Each query becomes one search step per retriever (fused with reciprocal rank fusion when
there are several), and the steps' results are merged in query order. Reuse, access checks and
revocation handling are the runtime's: a step is reused only if its signature (query, data
version, scope, relevant revocations) matches and the validator agrees.

Dependencies come from the list you pass, never from model text (project rule 4). If your
queries come from an LLM, the reuse is still exact for those queries; whether they were the
right queries is outside what this layer can check.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from deltaquery.evidence.access import AccessPolicy
from deltaquery.evidence.models import Evidence
from deltaquery.evidence.store import EvidenceStore
from deltaquery.operators.base import RANKED_PASSAGES, Operator
from deltaquery.operators.external import ExternalParams, ExternalRetriever
from deltaquery.operators.fusion import RRFOperator, RRFParams
from deltaquery.operators.merge import MergeOperator, MergeParams
from deltaquery.runtime.executor import Executor, NodeStatus
from deltaquery.runtime.models import Node, Plan


@dataclass(frozen=True)
class SearchResult:
    evidence: tuple[Evidence, ...]  # merged, in query order, duplicates removed
    per_query: dict[str, tuple[Evidence, ...]]
    searches_run: int  # calls that reached your search engine
    searches_reused: int
    texts: dict[str, str]  # evidence_id -> passage text, where known

    def text(self, e: Evidence) -> str | None:
        return self.texts.get(e.evidence_id)


class IncrementalSearch:
    def __init__(
        self,
        retrievers: Sequence[ExternalRetriever],
        policy: AccessPolicy,
        *,
        store: EvidenceStore | None = None,
        rrf_k: int = 60,
    ) -> None:
        if not retrievers:
            raise ValueError("at least one retriever")
        ids = [r.retriever_id for r in retrievers]
        if len(set(ids)) != len(ids):
            raise ValueError("retriever ids must be unique")
        self.retrievers = tuple(retrievers)
        self.policy = policy
        self.store = store or EvidenceStore(":memory:")
        self.rrf_k = rrf_k

    def plan(self, queries: Sequence[str], *, scope: str, top_k: int) -> Plan:
        nodes: list[Node] = []
        outputs: list[str] = []
        common: dict[str, Any] = {"access_scope": scope}
        for i, q in enumerate(dict.fromkeys(queries)):  # de-duplicate, keep order
            params = ExternalParams(query=q, top_k=top_k).model_dump(mode="json")
            ids = []
            for j, r in enumerate(self.retrievers):
                b = r.bound_versions
                nid = f"q{i}_r{j}"
                nodes.append(
                    Node(
                        id=nid,
                        operator=r.name,
                        canonical_parameters=params,
                        source_snapshot=b.source_snapshot,
                        index_version=b.index_version,
                        model_version=b.model_version,
                        output_contract=RANKED_PASSAGES,
                        **common,
                    )
                )
                ids.append(nid)
            if len(ids) == 1:
                outputs.append(ids[0])
                continue
            fused = RRFParams(k=self.rrf_k, top_k=top_k).model_dump(mode="json")
            nodes.append(
                Node(
                    id=f"q{i}_fused",
                    operator=RRFOperator.name,
                    canonical_parameters=fused,
                    input_ids=tuple(ids),
                    source_snapshot=None,
                    index_version=None,
                    model_version=None,
                    output_contract=RRFOperator.output_contract,
                    **common,
                )
            )
            outputs.append(f"q{i}_fused")
        if not outputs:
            raise ValueError("no queries")
        nodes.append(
            Node(
                id="merged",
                operator=MergeOperator.name,
                canonical_parameters=MergeParams().model_dump(mode="json"),
                input_ids=tuple(outputs),
                source_snapshot=None,
                index_version=None,
                model_version=None,
                output_contract=MergeOperator.output_contract,
                **common,
            )
        )
        return Plan(nodes=tuple(nodes), output_id="merged")

    async def search(
        self, queries: Sequence[str], *, principal: str, scope: str, top_k: int = 5
    ) -> SearchResult:
        """Raises AccessDenied (before any search) if `principal` may not read `scope`."""
        plan = self.plan(queries, scope=scope, top_k=top_k)
        # A fresh executor per call reads each retriever's current data_version.
        ops: list[Operator[Any]] = [*self.retrievers, RRFOperator(), MergeOperator()]
        result = await Executor(self.store, ops, self.policy).execute(plan, principal=principal)
        external = {n.id for n in plan.nodes if n.operator == ExternalRetriever.name}
        status = {t.node_id: t.status for t in result.trace}
        unique = list(dict.fromkeys(queries))
        per_query = {}
        for i, q in enumerate(unique):
            nid = f"q{i}_r0" if len(self.retrievers) == 1 else f"q{i}_fused"
            per_query[q] = result.artifacts[nid].evidence
        # Fusion and merge keep each passage's content hash, so texts are found by hash.
        texts: dict[str, str] = {}
        for art in result.artifacts.values():
            for e in art.evidence:
                for r in self.retrievers:
                    t = r.text_for(e)
                    if t is not None:
                        texts[e.evidence_id] = t
                        break
        return SearchResult(
            evidence=result.output.evidence,
            per_query=per_query,
            searches_run=sum(status[n] is NodeStatus.EXECUTED for n in external),
            searches_reused=sum(status[n] is NodeStatus.REUSED for n in external),
            texts=texts,
        )

    async def close(self) -> None:
        await self.store.close()
