"""Phase 20 pieces: column headers are display-only, and the exclusive label rerank."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from conftest import SCOPE
from test_fact_answers import Scripted, _intent, _setup, _texts

from deltaquery.eval.edgar_bench import FINANCE, table_headers
from deltaquery.eval.edgar_text import extract_blocks
from deltaquery.evidence.models import Artifact
from deltaquery.operators.base import ExecutionContext
from deltaquery.operators.rerank import LabelRerankOperator
from deltaquery.runtime.answer import FactAnswerGenerator, SpanResolver


def test_header_is_shown_but_never_validates_a_value() -> None:
    ps, ev = _setup()
    n = _texts(ps, ev).index("Total net sales | 416,161 | 391,035") + 1
    e = ev[n - 1]
    llm = Scripted(
        [{"facts": [{"entity": "acme", "metric": "revenue", "value": "2025", "passage": n}]}]
    )
    gen = FactAnswerGenerator(llm, SpanResolver(ps))  # type: ignore[arg-type]
    gen.context = {(e.source_id, e.span.start): "2025 | 2024"}
    ans = asyncio.run(gen.generate("q", ev, intent=_intent()))
    assert "(table columns: 2025 | 2024)" in llm.prompts[0]
    assert ans.abstained  # 2025 occurs only in the header


def test_headers_stay_within_their_table() -> None:
    blocks = extract_blocks(
        "<table><tr><td>x</td><td>2025</td><td>2024</td></tr>"
        "<tr><td>Sales</td><td>1</td><td>2</td></tr></table>"
        "<table><tr><td>Other</td><td>3</td></tr></table>"
    )
    assert table_headers(blocks) == [None, "x | 2025 | 2024", None]


def test_exclusive_rerank_drops_non_matching_only_when_something_matches() -> None:
    ps, ev = _setup()
    op = LabelRerankOperator(ps, FINANCE)
    ctx = ExecutionContext(signature="s", access_scope=SCOPE, now=datetime(2026, 1, 1, tzinfo=UTC))
    art = Artifact.model_construct(evidence=tuple(ev))

    def run(topic: str) -> int:
        p = op.parse_params({"topic": topic, "top_k": 5, "exclusive": True})
        return len(asyncio.run(op.run(p, [art], ctx)))

    assert run("revenue") == 2  # "Total net sales" and "Revenues"
    assert run("cash") == len(ev)  # nothing matches: unchanged
