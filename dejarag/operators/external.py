"""Bring your own retriever: wrap any search function (sync or async) as a DejaRAG operator.

Sync functions run in a worker thread. The function can call anything: a vector database,
Elasticsearch, a hosted search API. What DejaRAG needs from it, and cannot check by itself:

1. **Deterministic for a given `data_version`.** Same query, same visible documents, same
   result. If one signature ever produces two different results, the evidence store raises
   instead of continuing (so a violation is loud, not silent).
2. **`data_version` changes whenever the index or documents change.** It is part of every
   signature; forgetting to bump it allows stale reuse. When unsure, bump it.
3. **Excluded sources are never returned.** The function receives the revoked sources and
   must filter them *before* ranking (filtering after would leave fewer than top_k results
   and differ from a fresh search). Returning one is an error, never silently dropped.

With `scores_independent=True` (exact similarity search only), a revocation reruns only the
steps whose cached result contained a revoked source; see the constructor.

Revocations: by default any revocation in the scope reruns every external search step,
because we cannot know which documents a black-box search could have returned. That is
coarse but safe. Pass `domain` (query -> the sources it could ever return) to rerun only the
affected steps; it must over-approximate, and it is only exact if the function's scores do not
depend on which other documents are visible (true for plain vector similarity, not for BM25
with collection statistics).
"""

from __future__ import annotations

import asyncio
import inspect
import math
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dejarag.canonical import hash_canonical, sha256_hex
from dejarag.evidence.models import Artifact, CoverageType, Evidence, Span
from dejarag.operators.base import RANKED_PASSAGES, BoundVersions, ExecutionContext, Operator


class Hit(BaseModel):
    """One passage returned by an external search function."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(min_length=1)
    source_version: str = Field(min_length=1)  # e.g. a document hash or revision id
    text: str = Field(min_length=1)
    score: float
    start: int = Field(default=0, ge=0)  # offset of this passage within its source


@dataclass(frozen=True)
class SearchRequest:
    query: str
    top_k: int
    access_scope: str
    exclude_sources: frozenset[str]  # revoked: filter before ranking, never return


SearchFn = Callable[[SearchRequest], Awaitable[Sequence[Hit]] | Sequence[Hit]]
DomainFn = Callable[[str, str], frozenset[str]]  # (query, scope) -> sources it could return


class RetrieverContractError(RuntimeError):
    """The external function broke the contract above; nothing it returned is used."""


class ExternalParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str
    top_k: int = Field(ge=1, le=100)

    @field_validator("query")
    @classmethod
    def _canon(cls, v: str) -> str:
        # NFC + whitespace collapse only: the external engine may be case-sensitive.
        q = " ".join(unicodedata.normalize("NFC", v).split())
        if not q:
            raise ValueError("empty query")
        return q


class ExternalRetriever(Operator[ExternalParams]):
    name = "external"
    version = "1"
    output_contract = RANKED_PASSAGES
    params_model = ExternalParams
    min_inputs = 0
    max_inputs = 0

    def __init__(
        self,
        retriever_id: str,
        search: SearchFn,
        *,
        data_version: str,
        model_version: str | None = None,
        domain: DomainFn | None = None,
        scores_independent: bool = False,
        timeout_s: float = 30.0,
    ) -> None:
        """`scores_independent=True` declares that each document's score depends only on the
        query and that document, and that the function returns the exact top-k of the visible
        documents (no approximate index). Then a revocation reruns only searches whose cached
        result contained a revoked document; restoring a document still reruns them. True for
        exact (brute-force) vector similarity; false for BM25 (collection statistics) and for
        approximate nearest-neighbour indexes such as HNSW. If unsure, leave it False."""
        if not retriever_id or not data_version:
            raise ValueError("retriever_id and data_version are required")
        if scores_independent and domain is not None:
            raise ValueError("pass either domain or scores_independent, not both")
        self.retriever_id = retriever_id
        self.search = search
        self.data_version = data_version
        self.model_version = model_version
        self.domain = domain
        self.revocation_reuse = scores_independent
        self.timeout_s = timeout_s
        self._texts: dict[str, str] = {}  # content hash -> text, for display
        self._is_async = inspect.iscoroutinefunction(search) or inspect.iscoroutinefunction(
            type(search).__call__
        )

    @property
    def bound_versions(self) -> BoundVersions:
        # Read on every executor build, so bumping `data_version` takes effect on the next run.
        return BoundVersions(
            source_snapshot=hash_canonical(
                "external-data", {"id": self.retriever_id, "data": self.data_version}
            ),
            index_version=hash_canonical(
                "external-index", {"id": self.retriever_id, "data": self.data_version}
            ),
            model_version=self.model_version,
        )

    def access_dependencies(
        self, params: ExternalParams, access_scope: str, revoked: frozenset[str]
    ) -> frozenset[str]:
        if self.domain is None:
            return revoked  # black box: every revocation might matter
        return revoked & self.domain(params.query, access_scope)

    async def _call(self, req: SearchRequest) -> Sequence[Hit]:
        if self._is_async:
            out = self.search(req)
        else:
            # Note: a timed-out sync call keeps running in its thread; its result is discarded.
            out = await asyncio.to_thread(self.search, req)
        if inspect.isawaitable(out):
            out = await out
        if not isinstance(out, Sequence) or isinstance(out, (str, bytes)):
            raise RetrieverContractError(f"{self.retriever_id}: must return a list of Hit")
        if not all(isinstance(h, Hit) for h in out):
            raise RetrieverContractError(f"{self.retriever_id}: results must be Hit objects")
        return out

    def text_for(self, evidence: Evidence) -> str | None:
        """The passage text, if this process saw it (results reused from a persistent store
        after a restart have none)."""
        return self._texts.get(evidence.content_hash)

    async def run(
        self, params: ExternalParams, inputs: Sequence[Artifact], ctx: ExecutionContext
    ) -> Sequence[Evidence]:
        req = SearchRequest(params.query, params.top_k, ctx.access_scope, ctx.excluded_sources)
        hits = list(await asyncio.wait_for(self._call(req), timeout=self.timeout_s))
        if len(hits) > params.top_k:
            raise RetrieverContractError(f"{self.retriever_id}: more than top_k results")
        leaked = sorted({h.source_id for h in hits} & ctx.excluded_sources)
        if leaked:
            raise RetrieverContractError(f"{self.retriever_id}: returned revoked {leaked}")
        if not all(math.isfinite(h.score) for h in hits):
            raise RetrieverContractError(f"{self.retriever_id}: non-finite score")
        # Deterministic order even if the engine breaks ties arbitrarily.
        hits.sort(key=lambda h: (-h.score, h.source_id, h.start))
        out = []
        for h in hits:
            digest = sha256_hex(h.text)
            self._texts[digest] = h.text
            out.append(
                Evidence(
                    source_id=h.source_id,
                    source_version=h.source_version,
                    span=Span(start=h.start, end=h.start + len(h.text)),
                    content_hash=digest,
                    retrieval_node_id=ctx.signature,
                    score=h.score,
                    coverage_type=CoverageType.DENSE
                    if self.model_version
                    else CoverageType.LEXICAL,
                    created_at=ctx.now,
                )
            )
        return out
