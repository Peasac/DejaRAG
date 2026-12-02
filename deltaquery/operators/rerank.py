"""Row-label rerank: a deterministic final stage for table-heavy documents.

`label_rerank(topic, top_k)` takes one ranked candidate list and reorders it so passages whose
*row label* (the text before the first " | ", i.e. a table row's first cell) matches one of the
topic's `label_patterns` come first; ties keep the input order. It keeps `top_k`. It never
retrieves and reads only its input, so it adds no access dependencies of its own.

Why: in a 10-K many rows mean the same thing (segment, prior-year, quarterly revenue), and
similarity scores rank them alike; the consolidated line item carries its own label
("Total net sales", "Total assets"). Patterns come from the `Domain`, never from a model.

Passage text is resolved from the bound passage set and checked against the evidence content
hash; evidence that cannot be verified is treated as not matching (kept, ranked last).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from deltaquery.canonical import hash_canonical
from deltaquery.domain import DEFAULT_DOMAIN, Domain
from deltaquery.evidence.corpus import Passage, PassageSet
from deltaquery.evidence.models import Artifact, Evidence
from deltaquery.operators.base import (
    RANKED_PASSAGES,
    BoundVersions,
    ExecutionContext,
    Operator,
    ParameterError,
)

LABEL_SEP = " | "


class LabelRerankParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    topic: str
    top_k: int = Field(ge=1, le=100)
    # Keep only label-matching rows when at least one matches (else keep the order as is).
    exclusive: bool = False


def row_label(text: str) -> str | None:
    """The first cell of a table-row passage, or None for prose."""
    if LABEL_SEP not in text:
        return None
    return text.split(LABEL_SEP, 1)[0].strip()


class LabelRerankOperator(Operator[LabelRerankParams]):
    name = "label_rerank"
    output_contract = RANKED_PASSAGES
    params_model = LabelRerankParams
    min_inputs = 1
    max_inputs = 1

    def __init__(self, passages: PassageSet, domain: Domain = DEFAULT_DOMAIN) -> None:
        self.passages = passages
        self.patterns = {
            t.name: tuple(re.compile(p, re.I) for p in t.label_patterns)
            for t in domain.topics
            if t.label_patterns
        }
        fp = hash_canonical(
            "labels", {t.name: list(t.label_patterns) for t in domain.topics if t.label_patterns}
        )
        self.version = f"1+labels:{fp[:16]}"  # patterns decide the order: part of signatures
        self._by_key: dict[tuple[str, str, int, int], Passage] = {
            (p.source_id, p.source_version, p.span.start, p.span.end): p for p in passages.passages
        }

    @property
    def bound_versions(self) -> BoundVersions:
        return BoundVersions(
            source_snapshot=self.passages.source_snapshot,
            index_version=self.passages.version,
            model_version=None,
        )

    def parse_params(self, raw: dict[str, Any]) -> LabelRerankParams:
        params = super().parse_params(raw)
        if params.topic not in self.patterns:
            raise ParameterError(f"label_rerank: no label patterns for topic {params.topic!r}")
        return params

    def access_dependencies(
        self, params: LabelRerankParams, access_scope: str, revoked: frozenset[str]
    ) -> frozenset[str]:
        return frozenset()  # reads only its input, which carries its own revocations

    def _matches(self, e: Evidence, pats: tuple[re.Pattern[str], ...]) -> bool:
        p = self._by_key.get((e.source_id, e.source_version, e.span.start, e.span.end))
        if p is None or p.content_hash != e.content_hash:
            return False
        label = row_label(p.text)
        return label is not None and any(pat.fullmatch(label) for pat in pats)

    async def run(
        self, params: LabelRerankParams, inputs: Sequence[Artifact], ctx: ExecutionContext
    ) -> Sequence[Evidence]:
        pats = self.patterns[params.topic]
        ranked = list(inputs[0].evidence)
        hit = [self._matches(e, pats) for e in ranked]
        ordered = sorted(range(len(ranked)), key=lambda i: (not hit[i], i))
        if params.exclusive and any(hit):
            ordered = [i for i in ordered if hit[i]]
        return [
            ranked[i].model_copy(update={"retrieval_node_id": ctx.signature, "created_at": ctx.now})
            for i in ordered[: params.top_k]
        ]
