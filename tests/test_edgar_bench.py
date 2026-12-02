"""EDGAR world builder on hand-written blocks and the inline-XBRL fixture (no network)."""

from __future__ import annotations

from test_edgar_text import FACTS, FILING, HTML

from deltaquery.compiler.intent import Intent
from deltaquery.eval.edgar_bench import FINANCE, build_filing, passage_texts, section_of
from deltaquery.eval.edgar_text import Block
from deltaquery.evidence.corpus import Corpus, chunk_paragraphs


def B(text: str, table: bool = False) -> Block:
    return Block(text, [], table)


def test_sections_skip_toc_rows_and_cross_references() -> None:
    blocks = [
        B("Item 1. | Business | 3", True),  # table of contents (page number)
        B("Item 8. | Financial Statements | Page 40", True),
        B("PART I"),
        B("Item 1. | Business", True),  # real heading in a layout table
        B("We sell things."),
        B("ITEM 7. MANAGEMENT'S DISCUSSION"),
        B("Item 1. Business"),  # cross-reference: lower number, ignored
        B("Item 8 | Financial Statements", True),
        B("Total net sales | 10 | 9", True),
    ]
    assert section_of(blocks) == [
        "front", "front", "front", "item1", "item1", "item7", "item7", "item8", "item8",
    ]  # fmt: skip


def test_context_prefix_only_on_table_rows() -> None:
    blocks = [
        B("CONSOLIDATED STATEMENTS OF OPERATIONS"),
        B("Total net sales | 10 | 9", True),
        B("Net sales grew 10%."),
    ]
    with_ctx = passage_texts(blocks, "ACME CORP", "2025", context=True)
    assert with_ctx[1] == (
        "ACME CORP 10-K FY2025 | CONSOLIDATED STATEMENTS OF OPERATIONS: Total net sales | 10 | 9"
    )
    assert with_ctx[2] == "Net sales grew 10%."
    assert passage_texts(blocks, "ACME CORP", "2025", context=False)[1] == blocks[1].text


def test_gold_points_at_the_tagged_passage_with_the_api_value() -> None:
    docs, gold, shown, _ = build_filing("ACME", "ACME CORP", 1, FILING, HTML, FACTS, context=True)
    assert set(gold) == {"revenue", "total_assets"}  # net income: no API value -> no slot
    assert shown == {"revenue": ["383,285"], "total_assets": ["352,583"]}
    corpus = Corpus(docs)
    by_id = {d.source_id: d for d in corpus.documents}
    ((sid, idx),) = gold["revenue"]
    passage = chunk_paragraphs(by_id[sid])[idx]
    assert "383,285" in passage.text and passage.entity == "acme"
    ((sid, idx),) = gold["total_assets"]
    assert chunk_paragraphs(by_id[sid])[idx].text.endswith("Total assets | 352,583")


def test_finance_domain_validates_intents() -> None:
    it = Intent.model_validate(
        {"task": "compare", "entities": ["aapl", "msft"], "dimensions": ["revenue", "cash"]},
        context={"domain": FINANCE},
    )
    assert it.dimensions == ("cash", "revenue")
