"""Row-label rerank: label parsing, stable reordering, and planner wiring (no network)."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime

from conftest import SCOPE

from deltaquery.compiler.intent import Intent
from deltaquery.compiler.planner import PLANNER_VARIANTS, Planner, PlannerConfig
from deltaquery.eval.edgar_bench import FINANCE
from deltaquery.evidence.corpus import Corpus, PassageSet, SourceDocument
from deltaquery.evidence.models import Artifact, CoverageType
from deltaquery.operators.base import ExecutionContext, passage_evidence
from deltaquery.operators.bm25 import BM25Index
from deltaquery.operators.dense import DenseIndex
from deltaquery.operators.embedding import HashingEmbedder
from deltaquery.operators.rerank import LabelRerankOperator, row_label

ROWS = [
    "Products | 300,000 | 290,000",
    "Total net sales | 416,161 | 391,035",
    "Net sales grew 6% in fiscal 2025.",
    "Net sales | 100 | 90",
    "Total assets | 352,583 | 364,980",
]


def test_row_label() -> None:
    assert row_label("Total net sales | 1 | 2") == "Total net sales"
    assert row_label("Net sales grew 6%.") is None


def test_label_patterns_match_line_items_not_neighbours() -> None:
    pats = [re.compile(p, re.I) for p in FINANCE.topic("revenue").label_patterns]

    def hit(label: str) -> bool:
        return any(p.fullmatch(label) for p in pats)

    assert hit("Total net sales") and hit("Revenues") and hit("Net revenue")
    assert hit("Sales to customers") and hit("Total revenues")
    assert not hit("Products") and not hit("Cost of sales") and not hit("Revenue growth")


def _passages() -> PassageSet:
    doc = SourceDocument(
        source_id="acme-10k-item8", entity="acme", title="t", text="\n\n".join(ROWS),
        access_scope=SCOPE,
    )  # fmt: skip
    return PassageSet(Corpus([doc]))


def test_rerank_puts_labelled_rows_first_keeping_order() -> None:
    ps = _passages()
    op = LabelRerankOperator(ps, FINANCE)
    ctx = ExecutionContext(
        signature="sig", access_scope=SCOPE, now=datetime(2026, 1, 1, tzinfo=UTC)
    )
    ev = [
        passage_evidence(p, score=1.0 - i / 10, coverage=CoverageType.FUSED, ctx=ctx)
        for i, p in enumerate(ps.passages)
    ]
    art = Artifact.model_construct(evidence=tuple(ev))
    params = op.parse_params({"topic": "revenue", "top_k": 3, "exclusive": False})
    out = asyncio.run(op.run(params, [art], ctx))
    texts = [next(p.text for p in ps.passages if p.span == e.span) for e in out]
    assert texts == ["Total net sales | 416,161 | 391,035", "Net sales | 100 | 90", ROWS[0]]


def test_planner_adds_rerank_only_for_topics_with_label_patterns(
    index: BM25Index, dense_index: DenseIndex
) -> None:
    cloud = Planner(
        PlannerConfig(bm25=index, dense=dense_index, access_scope=SCOPE, **PLANNER_VARIANTS["R3"])  # type: ignore[arg-type]
    )
    it = Intent.model_validate({"task": "describe", "entities": ["aws"], "dimensions": ["pricing"]})
    assert not any(n.operator == "label_rerank" for n in cloud.build(it).nodes)

    ps = _passages()
    bm, de = BM25Index(ps), asyncio.run(DenseIndex.build(ps, HashingEmbedder()))
    fin = Planner(
        PlannerConfig(
            bm25=bm, dense=de, access_scope=SCOPE, domain=FINANCE, **PLANNER_VARIANTS["R3"]
        )  # type: ignore[arg-type]
    )
    nodes = {
        n.id: n
        for n in fin.build(
            Intent.model_validate(
                {"task": "describe", "entities": ["acme"], "dimensions": ["revenue"]},
                context={"domain": FINANCE},
            )
        ).nodes
    }
    assert nodes["acme__revenue"].operator == "label_rerank"
    assert nodes["acme__revenue"].input_ids == ("acme__revenue__fused",)
    assert nodes["acme__revenue__fused"].canonical_parameters["top_k"] == 30
    assert nodes["acme__revenue"].canonical_parameters == {
        "topic": "revenue",
        "top_k": 5,
        "exclusive": False,
    }


def test_library_default_equals_r3_for_finance_and_is_unchanged_for_cloud(
    index: BM25Index, dense_index: DenseIndex
) -> None:
    ps = _passages()
    bm, de = BM25Index(ps), asyncio.run(DenseIndex.build(ps, HashingEmbedder()))
    it = Intent.model_validate(
        {"task": "describe", "entities": ["acme"], "dimensions": ["revenue", "cash"]},
        context={"domain": FINANCE},
    )
    default = Planner(PlannerConfig(bm25=bm, dense=de, access_scope=SCOPE, domain=FINANCE))
    r3 = Planner(
        PlannerConfig(
            bm25=bm, dense=de, access_scope=SCOPE, domain=FINANCE, **PLANNER_VARIANTS["R3"]
        )  # type: ignore[arg-type]
    )
    assert default.build(it) == r3.build(it)

    cloud_it = Intent.model_validate(
        {"task": "compare", "entities": ["aws", "gcp"], "dimensions": ["pricing", "backup"]}
    )
    cloud_default = Planner(PlannerConfig(bm25=index, dense=dense_index, access_scope=SCOPE))
    cloud_c = Planner(
        PlannerConfig(bm25=index, dense=dense_index, access_scope=SCOPE, **PLANNER_VARIANTS["C"])  # type: ignore[arg-type]
    )
    assert cloud_default.build(cloud_it) == cloud_c.build(cloud_it)
