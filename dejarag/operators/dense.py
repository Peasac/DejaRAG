"""Dense retrieval over the shared passage set: exact cosine search (no ANN in the MVP).

At ~tens of passages exact search is cheap and, unlike an ANN index, has no approximation that
could differ between full and incremental runs. FAISS/Qdrant can replace `search` later behind
the same operator, with its own index version.

Query canonicalization is deliberately weak (NFC + whitespace collapse only): an arbitrary
embedding model may be case- or punctuation-sensitive, so anything stronger could merge queries
that are not the same computation.
"""

from __future__ import annotations

import asyncio
import unicodedata
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dejarag.canonical import hash_canonical, normalize_entity_id
from dejarag.evidence.corpus import Passage, PassageSet
from dejarag.evidence.models import Artifact, CoverageType, Evidence
from dejarag.operators.base import (
    RANKED_PASSAGES,
    BoundVersions,
    ExecutionContext,
    Operator,
    passage_evidence,
    rank,
)
from dejarag.operators.embedding import Embedder, EmbeddingError

SEARCH_VERSION = "exact-cosine-v2"  # v2: float32 matrix, scores rounded to 1e-9


def canonical_dense_query(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


class DenseParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str
    top_k: int = Field(ge=1, le=100)
    entity: str | None = None

    @field_validator("query")
    @classmethod
    def _canon_query(cls, v: str) -> str:
        q = canonical_dense_query(v)
        if not q:
            raise ValueError("empty query")
        return q

    @field_validator("entity")
    @classmethod
    def _canon_entity(cls, v: str | None) -> str | None:
        return None if v is None else normalize_entity_id(v)


def _as_matrix(vectors: Sequence[Sequence[float]], *, count: int, dim: int) -> np.ndarray:
    """Validate (count, dim, finiteness) and L2-normalize into a float32 matrix."""
    if len(vectors) != count:
        raise EmbeddingError(f"expected {count} vectors, got {len(vectors)}")
    if count == 0:
        return np.zeros((0, dim), dtype=np.float32)
    if any(len(v) != dim for v in vectors):
        raise EmbeddingError(f"expected dim {dim}")
    m = np.asarray(vectors, dtype=np.float64)
    if not np.isfinite(m).all():
        raise EmbeddingError("embedding contains non-finite values")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    m = np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)
    return m.astype(np.float32)


class DenseIndex:
    """Use `await DenseIndex.build(...)`; passage vectors are computed once per snapshot and
    held as one L2-normalized float32 matrix (memory: passages x dim x 4 bytes)."""

    def __init__(self, passages: PassageSet, embedder: Embedder, matrix: np.ndarray):
        if matrix.shape != (len(passages.passages), embedder.dim):
            raise ValueError("one vector per passage required")
        self.passages = passages
        self.embedder = embedder
        self.snapshot_id = passages.source_snapshot
        self.model_version = embedder.model_version
        self._matrix = matrix
        self.version = hash_canonical(
            "index",
            {
                "kind": "dense",
                "passages": passages.version,
                "model": embedder.model_version,
                "search": SEARCH_VERSION,
            },
        )

    @classmethod
    async def build(
        cls,
        passages: PassageSet,
        embedder: Embedder,
        *,
        timeout_s: float = 120.0,
        batch_size: int = 256,
    ) -> DenseIndex:
        """`timeout_s` applies per batch of `batch_size` passages."""
        texts = [p.text for p in passages.passages]
        parts: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            raw = await asyncio.wait_for(embedder.embed(chunk), timeout=timeout_s)
            parts.append(_as_matrix(raw, count=len(chunk), dim=embedder.dim))
        matrix = np.vstack(parts) if parts else np.zeros((0, embedder.dim), dtype=np.float32)
        return cls(passages, embedder, matrix)

    async def search(
        self,
        query: str,
        *,
        top_k: int,
        entity: str | None,
        access_scope: str,
        exclude_sources: frozenset[str] = frozenset(),
    ) -> list[tuple[Passage, float]]:
        raw = await self.embedder.embed([query])
        q = _as_matrix(raw, count=1, dim=self.embedder.dim)[0].astype(np.float64)
        cands = self.passages.candidates(
            entity=entity, access_scope=access_scope, exclude_sources=exclude_sources
        )
        if not cands:
            return []
        idx = np.fromiter((i for i, _ in cands), dtype=np.int64, count=len(cands))
        scores = self._matrix[idx].astype(np.float64) @ q
        # Scores are rounded so ties do not depend on summation order (BLAS may vary it).
        return rank(
            [(p, round(float(sc), 9)) for (_, p), sc in zip(cands, scores, strict=True)], top_k
        )


class DenseOperator(Operator[DenseParams]):
    name = "dense"
    version = "1"
    output_contract = RANKED_PASSAGES
    params_model = DenseParams
    min_inputs = 0
    max_inputs = 0

    def __init__(self, index: DenseIndex, *, revocation_reuse: bool = False) -> None:
        """`revocation_reuse=True` lets a result be reused across revocations of sources it
        does not contain (Operator.revocation_reuse). Valid here: search is exact cosine over
        the visible candidates, each score depends only on query and passage, and ties are
        broken deterministically. Off by default."""
        self.index = index
        self.revocation_reuse = revocation_reuse

    @property
    def bound_versions(self) -> BoundVersions:
        return BoundVersions(
            source_snapshot=self.index.snapshot_id,
            index_version=self.index.version,
            model_version=self.index.model_version,
        )

    def access_dependencies(
        self, params: DenseParams, access_scope: str, revoked: frozenset[str]
    ) -> frozenset[str]:
        # A passage's score does not depend on which other passages are excluded
        # (cosine against a fixed query vector), so only revocations inside the filtered
        # domain can change the top-k.
        domain = self.index.passages.domain_sources(entity=params.entity, access_scope=access_scope)
        return revoked & domain

    async def run(
        self, params: DenseParams, inputs: Sequence[Artifact], ctx: ExecutionContext
    ) -> Sequence[Evidence]:
        hits = await self.index.search(
            params.query,
            top_k=params.top_k,
            entity=params.entity,
            access_scope=ctx.access_scope,
            exclude_sources=ctx.excluded_sources,
        )
        return [passage_evidence(p, score=s, coverage=CoverageType.DENSE, ctx=ctx) for p, s in hits]
