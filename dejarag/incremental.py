"""Incremental search on top of an existing RAG pipeline, without DejaRAG's planner or LLM.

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

Persistence: pass `store="cache.sqlite3"` to keep reusable results (and their passage text)
across restarts, or `store="postgresql://..."` to share them between servers. Sync code can
call `search_sync`; search functions may be sync or async.

Dependencies come from the list you pass, never from model text (project rule 4). If your
queries come from an LLM, the reuse is still exact for those queries; whether they were the
right queries is outside what this layer can check.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from dejarag.evidence.access import AccessControl
from dejarag.evidence.models import Evidence
from dejarag.evidence.store import EvidenceStore
from dejarag.operators.base import RANKED_PASSAGES, Operator
from dejarag.operators.external import ExternalParams, ExternalRetriever
from dejarag.operators.fusion import RRFOperator, RRFParams
from dejarag.operators.merge import MergeOperator, MergeParams
from dejarag.runtime.executor import ExecutionResult, Executor, NodeStatus
from dejarag.runtime.models import Node, Plan


@dataclass(frozen=True)
class _Executed:
    execution: ExecutionResult
    missing_texts: bool


@dataclass(frozen=True)
class SearchResult:
    evidence: tuple[Evidence, ...]  # merged, in query order, duplicates removed
    per_query: dict[str, tuple[Evidence, ...]]
    searches_run: int  # full searches that reached your search engine
    searches_reused: int
    texts: dict[str, str]  # evidence_id -> passage text, where known
    # Searches over only the sources changed since an earlier result (see apply_update).
    searches_patched: int = 0

    def text(self, e: Evidence) -> str | None:
        return self.texts.get(e.evidence_id)


class IncrementalSearch:
    def __init__(
        self,
        retrievers: Sequence[ExternalRetriever],
        policy: AccessControl,
        *,
        store: EvidenceStore | str | Path | None = None,
        rrf_k: int = 60,
        max_cached_per_scope: int | None = None,
    ) -> None:
        """`store`: an EvidenceStore, a SQLite file path (persists across restarts; shared by
        processes on one machine), a PostgreSQL URL (shared by several servers; needs
        `pip install "dejarag[postgres]"`), or None (in memory). `max_cached_per_scope`: if
        set, keep at most this many cached steps per scope, least recently used evicted first.
        Eviction is always safe: an evicted step is simply searched again."""
        if not retrievers:
            raise ValueError("at least one retriever")
        ids = [r.retriever_id for r in retrievers]
        if len(set(ids)) != len(ids):
            raise ValueError("retriever ids must be unique")
        self.retrievers = tuple(retrievers)
        self.policy = policy
        if max_cached_per_scope is not None and max_cached_per_scope < 0:
            raise ValueError("max_cached_per_scope must be >= 0")
        if store is None:
            store = EvidenceStore(":memory:")
        elif isinstance(store, (str, Path)):
            store = EvidenceStore(store)
        self.store = store
        self.rrf_k = rrf_k
        self.max_cached_per_scope = max_cached_per_scope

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

    async def _execute(
        self, plan: Plan, principal: str, *, reuse: bool
    ) -> tuple[_Executed, dict[str, str]]:
        # A fresh executor per call reads each retriever's current data_version.
        ops: list[Operator[Any]] = [*self.retrievers, RRFOperator(), MergeOperator()]
        result = await Executor(self.store, ops, self.policy).execute(
            plan, principal=principal, reuse=reuse
        )
        # Fusion and merge keep each passage's content hash, so texts are found by hash.
        texts: dict[str, str] = {}
        by_hash: dict[str, str] = {}
        missing: set[str] = set()
        for art in result.artifacts.values():
            for e in art.evidence:
                for r in self.retrievers:
                    t = r.text_for(e)
                    if t is not None:
                        by_hash[e.content_hash] = t
                        break
                else:
                    missing.add(e.content_hash)
        await self.store.put_texts(by_hash)
        by_hash.update(await self.store.get_texts(missing - by_hash.keys()))
        for art in result.artifacts.values():
            for e in art.evidence:
                if e.content_hash in by_hash:
                    texts[e.evidence_id] = by_hash[e.content_hash]
        all_ids = {e.evidence_id for a in result.artifacts.values() for e in a.evidence}
        return _Executed(result, missing_texts=bool(all_ids - texts.keys())), texts

    async def search(
        self, queries: Sequence[str], *, principal: str, scope: str, top_k: int = 5
    ) -> SearchResult:
        """Raises AccessDenied (before any search or reuse) if `principal` may not read `scope`,
        or PolicyUnavailable if the authorization backend fails."""
        plan = self.plan(queries, scope=scope, top_k=top_k)
        result, texts = await self._execute(plan, principal, reuse=True)
        if result.missing_texts:
            # Another process sharing the store saved a result before its passage text, or
            # evicted the text of a result this process still holds in memory. Rare; searching
            # again (no reuse) gives the same evidence with its text.
            self.store.clear_memory_cache()
            result, texts = await self._execute(plan, principal, reuse=False)
        external = {n.id for n in plan.nodes if n.operator == ExternalRetriever.name}
        status = {t.node_id: t.status for t in result.execution.trace}
        unique = list(dict.fromkeys(queries))
        per_query = {}
        for i, q in enumerate(unique):
            nid = f"q{i}_r0" if len(self.retrievers) == 1 else f"q{i}_fused"
            per_query[q] = result.execution.artifacts[nid].evidence
        if self.max_cached_per_scope is not None:
            await self.store.evict(scope=scope, max_artifacts=self.max_cached_per_scope)
        return SearchResult(
            evidence=result.execution.output.evidence,
            per_query=per_query,
            searches_run=sum(status[n] is NodeStatus.EXECUTED for n in external),
            searches_reused=sum(status[n] is NodeStatus.REUSED for n in external),
            texts=texts,
            searches_patched=sum(status[n] is NodeStatus.PATCHED for n in external),
        )

    def search_sync(
        self, queries: Sequence[str], *, principal: str, scope: str, top_k: int = 5
    ) -> SearchResult:
        """Blocking version of `search` for code without an event loop."""
        _no_running_loop("search_sync")
        return asyncio.run(self.search(queries, principal=principal, scope=scope, top_k=top_k))

    async def close(self) -> None:
        await self.store.close()

    def close_sync(self) -> None:
        _no_running_loop("close_sync")
        asyncio.run(self.close())

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close_sync()


def _no_running_loop(name: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(f"{name} called inside a running event loop; use the async method")
