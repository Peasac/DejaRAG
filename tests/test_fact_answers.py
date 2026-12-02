"""Structured fact answers: every value must appear in the passage it cites; anything else is
dropped, and the model never decides what counts as supported (no network)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from conftest import SCOPE

from deltaquery.api.views import answer_view
from deltaquery.compiler.intent import Intent
from deltaquery.eval.edgar_bench import FINANCE
from deltaquery.evidence.corpus import Corpus, PassageSet, SourceDocument
from deltaquery.evidence.models import CoverageType
from deltaquery.llm.base import LLMError
from deltaquery.operators.base import ExecutionContext, passage_evidence
from deltaquery.runtime.answer import (
    AnswerGenerator,
    FactAnswerGenerator,
    SpanResolver,
    normalize_number,
    number_in_text,
)

ROWS = {
    "acme": ["Total net sales | 416,161 | 391,035", "Total assets | 352,583 | 364,980"],
    "zeta": ["Revenues | 1,200 | 1,100", "Diluted | 6.08 | 5.67"],
}


def test_number_helpers() -> None:
    assert normalize_number("$416,161") == "416161"
    assert normalize_number("(1,200)") == "1200"
    assert normalize_number("6.08") == "6.08"
    assert normalize_number("416 million") is None
    assert number_in_text("416161", "Total net sales | 416,161 | 391,035")
    assert number_in_text("6.08", "Diluted | 6.08 | 5.67")
    assert not number_in_text("6.0", "Diluted | 6.08")  # no partial numbers
    assert not number_in_text("16,161", "Total | 416,161")
    assert not number_in_text("416", "Total | 416,161")


class Scripted:
    model_version = "scripted@0"

    def __init__(self, outputs: list[Any]) -> None:
        self.outputs = outputs
        self.prompts: list[str] = []

    async def complete_json(self, *, user: str, **_: Any) -> dict[str, Any]:
        self.prompts.append(user)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out  # type: ignore[no-any-return]


def _setup() -> tuple[PassageSet, list[Any]]:
    docs = [
        SourceDocument(
            source_id=f"{e}-10k-item8",
            entity=e,
            title="t",
            text="\n\n".join(rows),
            access_scope=SCOPE,
        )
        for e, rows in ROWS.items()
    ]
    ps = PassageSet(Corpus(docs))
    ctx = ExecutionContext(signature="s", access_scope=SCOPE, now=datetime(2026, 1, 1, tzinfo=UTC))
    ev = [passage_evidence(p, score=1.0, coverage=CoverageType.FUSED, ctx=ctx) for p in ps.passages]
    return ps, ev


def _intent() -> Intent:
    return Intent.model_validate(
        {"task": "compare", "entities": ["acme", "zeta"], "dimensions": ["revenue"]},
        context={"domain": FINANCE},
    )


def _texts(ps: PassageSet, ev: list[Any]) -> list[str]:
    by_span = {(p.source_id, p.span.start): p.text for p in ps.passages}
    return [by_span[(e.source_id, e.span.start)] for e in ev]


def test_only_values_found_in_their_cited_passage_survive() -> None:
    ps, ev = _setup()
    texts = _texts(ps, ev)
    n_acme = texts.index("Total net sales | 416,161 | 391,035") + 1
    n_zeta = texts.index("Revenues | 1,200 | 1,100") + 1
    llm = Scripted(
        [
            {
                "facts": [
                    {"entity": "acme", "metric": "revenue", "value": "416,161", "passage": n_acme},
                    # duplicate pair: first valid one wins
                    {"entity": "acme", "metric": "revenue", "value": "391,035", "passage": n_acme},
                    # value not in the cited passage (hallucinated or wrong citation): dropped
                    {"entity": "zeta", "metric": "revenue", "value": "1,300", "passage": n_zeta},
                    # pair not asked about: dropped
                    {"entity": "zeta", "metric": "cash", "value": "1,200", "passage": n_zeta},
                    # passage number out of range: dropped
                    {"entity": "zeta", "metric": "revenue", "value": "1,200", "passage": 99},
                ]
            }
        ]
    )
    gen = FactAnswerGenerator(llm, SpanResolver(ps))  # type: ignore[arg-type]
    names = {"acme": "Acme", "zeta": "Zeta"}
    ans = asyncio.run(gen.generate("q", ev, intent=_intent(), names=names))
    assert not ans.abstained
    assert [(f.entity, f.metric, f.value) for f in ans.facts] == [("acme", "revenue", "416,161")]
    assert ans.reason == "4 unsupported values dropped"
    assert ans.facts[0].citation.quote == "Total net sales | 416,161 | 391,035"
    assert ans.text == "Acme revenue: 416,161"
    assert "entity acme (Acme), metric revenue" in llm.prompts[0]


def test_nothing_valid_abstains_and_bad_output_fails_closed() -> None:
    ps, ev = _setup()
    gen = FactAnswerGenerator(
        Scripted(
            [{"facts": [{"entity": "acme", "metric": "revenue", "value": "7", "passage": 1}]}]
        ),  # type: ignore[arg-type]
        SpanResolver(ps),
    )
    ans = asyncio.run(gen.generate("q", ev, intent=_intent()))
    assert ans.abstained and ans.reason == "no validated facts (1 dropped)" and not ans.facts

    gen = FactAnswerGenerator(Scripted([LLMError("x"), {"facts": "nope"}]), SpanResolver(ps))  # type: ignore[arg-type]
    ans = asyncio.run(gen.generate("q", ev, intent=_intent()))
    assert ans.abstained and ans.reason is not None and "unvalidated" in ans.reason

    assert asyncio.run(gen.generate("q", [], intent=_intent())).reason == "no evidence"


def test_schema_restricts_pairs_to_the_intent() -> None:
    s = FactAnswerGenerator.schema(["zeta", "acme"], ["revenue"])
    item = s["properties"]["facts"]["items"]["properties"]
    assert item["entity"]["enum"] == ["acme", "zeta"] and item["metric"]["enum"] == ["revenue"]


def test_dropped_evidence_is_reported_on_answers_and_abstentions() -> None:
    ps, ev = _setup()
    n = _texts(ps, ev).index("Total net sales | 416,161 | 391,035") + 1
    good = {"facts": [{"entity": "acme", "metric": "revenue", "value": "416,161", "passage": n}]}

    def run(outputs: list[Any], cap: int) -> Any:
        gen = FactAnswerGenerator(Scripted(outputs), SpanResolver(ps), max_evidence=cap)  # type: ignore[arg-type]
        return asyncio.run(gen.generate("q", ev, intent=_intent()))

    full = run([good], len(ev))
    assert not full.abstained and full.evidence_dropped == 0
    cut = run([good], n)
    assert not cut.abstained and cut.evidence_dropped == len(ev) - n
    failed = run([LLMError("x"), LLMError("x")], 1)
    assert failed.abstained and failed.evidence_dropped == len(ev) - 1


def test_free_text_answers_report_dropped_evidence() -> None:
    ps, ev = _setup()
    out = {"sentences": [{"text": "t", "citations": [1]}], "abstain": False}
    gen = AnswerGenerator(Scripted([out]), SpanResolver(ps), max_evidence=1)  # type: ignore[arg-type]
    ans = asyncio.run(gen.generate("q", ev))
    assert ans.evidence_dropped == len(ev) - 1
    view = answer_view(ans)
    assert view is not None and view.evidence_dropped == len(ev) - 1
