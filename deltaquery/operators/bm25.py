"""Minimal deterministic BM25 over the shared passage set.

Determinism: query terms are deduplicated and sorted before scoring (so float summation order
is fixed), and ties are broken by (source_id, span start). Because scoring only depends on the
*set* of query tokens, the canonical query is that sorted token set; two queries that tokenize
to the same set therefore share a signature, and that equivalence is exact, not approximate.

Security: document frequencies and average length are computed per search, over the candidate
passages only (same scope, not revoked, same entity filter). With corpus-wide statistics the
scores, and so the order, of visible passages would reveal which words hidden passages contain
(Buettcher & Clarke, FAST 2005). A result is therefore a function of the candidates alone.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from deltaquery.canonical import hash_canonical, normalize_entity_id
from deltaquery.evidence.corpus import Passage, PassageSet
from deltaquery.evidence.models import Artifact, CoverageType, Evidence
from deltaquery.operators.base import (
    RANKED_PASSAGES,
    BoundVersions,
    ExecutionContext,
    Operator,
    passage_evidence,
    rank,
)

TOKENIZER_VERSION = "casefold-alnum-v1"
STATS_VERSION = "candidates-v1"  # was corpus-wide, which leaked hidden passages
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def canonical_query(text: str) -> str:
    return " ".join(sorted(set(tokenize(text))))


class BM25Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str
    top_k: int = Field(ge=1, le=100)
    entity: str | None = None

    @field_validator("query")
    @classmethod
    def _canon_query(cls, v: str) -> str:
        q = canonical_query(v)
        if not q:
            raise ValueError("query has no searchable tokens")
        return q

    @field_validator("entity")
    @classmethod
    def _canon_entity(cls, v: str | None) -> str | None:
        return None if v is None else normalize_entity_id(v)


class BM25Index:
    def __init__(self, passages: PassageSet, *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.passages = passages
        self.snapshot_id = passages.source_snapshot
        self._tf = [Counter(tokenize(p.text)) for p in passages.passages]
        self._len = [sum(tf.values()) for tf in self._tf]
        self.version = hash_canonical(
            "index",
            {
                "kind": "bm25",
                "passages": passages.version,
                "tokenizer": TOKENIZER_VERSION,
                "stats": STATS_VERSION,
                "k1": k1,
                "b": b,
            },
        )

    def search(
        self,
        query: str,
        *,
        top_k: int,
        entity: str | None,
        access_scope: str,
        exclude_sources: frozenset[str] = frozenset(),
    ) -> list[tuple[Passage, float]]:
        terms = sorted(set(tokenize(query)))
        scored: list[tuple[Passage, float]] = []
        cands = self.passages.candidates(
            entity=entity, access_scope=access_scope, exclude_sources=exclude_sources
        )
        n = len(cands)
        avgdl = (sum(self._len[i] for i, _ in cands) / n) if n else 0.0
        if avgdl == 0.0:
            return []
        df = {t: sum(t in self._tf[i] for i, _ in cands) for t in terms}
        idf = {t: math.log((n - d + 0.5) / (d + 0.5) + 1.0) for t, d in df.items()}
        for i, p in cands:
            tf = self._tf[i]
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / avgdl)
            score = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    score += idf[t] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append((p, score))
        return rank(scored, top_k)


class BM25Operator(Operator[BM25Params]):
    name = "bm25"
    version = "2"
    output_contract = RANKED_PASSAGES
    params_model = BM25Params
    min_inputs = 0
    max_inputs = 0

    def __init__(self, index: BM25Index) -> None:
        self.index = index

    @property
    def bound_versions(self) -> BoundVersions:
        return BoundVersions(
            source_snapshot=self.index.snapshot_id,
            index_version=self.index.version,
            model_version=None,
        )

    def access_dependencies(
        self, params: BM25Params, access_scope: str, revoked: frozenset[str]
    ) -> frozenset[str]:
        # Scores and statistics are functions of the candidate passages alone, so only
        # revocations inside the filtered domain can change the result. Any of them can, even
        # one whose passages are not in the result (it changes the statistics).
        domain = self.index.passages.domain_sources(entity=params.entity, access_scope=access_scope)
        return revoked & domain

    async def run(
        self, params: BM25Params, inputs: Sequence[Artifact], ctx: ExecutionContext
    ) -> Sequence[Evidence]:
        hits = self.index.search(
            params.query,
            top_k=params.top_k,
            entity=params.entity,
            access_scope=ctx.access_scope,
            exclude_sources=ctx.excluded_sources,
        )
        return [
            passage_evidence(p, score=s, coverage=CoverageType.LEXICAL, ctx=ctx) for p, s in hits
        ]
