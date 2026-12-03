"""Security: what a search returns must not depend on passages the caller may not see."""

from __future__ import annotations

import asyncio

import pytest

from deltaquery.evidence.corpus import Corpus, PassageSet, SourceDocument
from deltaquery.operators.bm25 import BM25Index, BM25Operator, BM25Params
from deltaquery.operators.dense import DenseIndex
from deltaquery.operators.embedding import HashingEmbedder


def _doc(sid: str, text: str, scope: str = "pub", entity: str = "acme") -> SourceDocument:
    return SourceDocument(source_id=sid, entity=entity, title="t", text=text, access_scope=scope)


VISIBLE = [
    _doc("p1", "merger update filler filler"),
    _doc("p2", "layoff update filler filler"),
    _doc("p3", "other filler words here"),
]


def _hidden(word: str, scope: str) -> list[SourceDocument]:
    return [_doc(f"h{i}", f"{word} secret " + "pad " * 20, scope) for i in range(5)]


HIDDEN_IDS = frozenset(f"h{i}" for i in range(5))
Hits = list[tuple[str, float]]


def _bm25(docs: list[SourceDocument], excluded: frozenset[str], entity: str | None) -> Hits:
    hits = BM25Index(PassageSet(Corpus(docs))).search(
        "merger layoff", top_k=3, entity=entity, access_scope="pub", exclude_sources=excluded
    )
    return [(p.source_id, s) for p, s in hits]


def _dense(docs: list[SourceDocument], excluded: frozenset[str], entity: str | None) -> Hits:
    async def go() -> Hits:
        idx = await DenseIndex.build(PassageSet(Corpus(docs)), HashingEmbedder())
        hits = await idx.search(
            "merger layoff", top_k=3, entity=entity, access_scope="pub", exclude_sources=excluded
        )
        return [(p.source_id, s) for p, s in hits]

    return asyncio.run(go())


@pytest.mark.parametrize("search", [_bm25, _dense])
@pytest.mark.parametrize("entity", [None, "acme"])
@pytest.mark.parametrize("word", ["merger", "layoff", "unrelated"])
@pytest.mark.parametrize("how", ["other_scope", "revoked"])
def test_hidden_passages_change_neither_scores_nor_order(
    search: object, entity: str | None, word: str, how: str
) -> None:
    assert callable(search)
    scope, excluded = ("hr", frozenset()) if how == "other_scope" else ("pub", HIDDEN_IDS)
    base = search(VISIBLE, frozenset(), entity)
    assert base
    assert search(VISIBLE + _hidden(word, scope), excluded, entity) == base


def test_bm25_depends_on_every_revocation_in_its_domain() -> None:
    other = _doc("z1", "merger", entity="zeta")
    op = BM25Operator(BM25Index(PassageSet(Corpus([*VISIBLE, other]))))
    params = BM25Params(query="merger", top_k=1, entity="acme")
    # p3 is never in the result, but it is part of the statistics
    deps = op.access_dependencies(params, "pub", frozenset({"p3", "z1"}))
    assert deps == frozenset({"p3"})


def test_no_searchable_candidates_returns_nothing() -> None:
    assert _bm25(VISIBLE, frozenset({"p1", "p2", "p3"}), None) == []


def test_revoking_a_document_outside_the_result_can_change_the_result() -> None:
    """Why reuse must not check only the documents *in* a cached result: the statistics are a
    function of every candidate, so `exact_provenance` (eval baseline) is not exact."""
    docs = [
        _doc("a", "merger filler"),
        _doc("b", "layoff filler"),
        _doc("c", "layoff filler"),
        *[_doc(f"z{i}", "merger " + "pad " * 60) for i in range(4)],
    ]
    top = dict(query="merger layoff", top_k=1, entity=None, access_scope="pub")
    index = BM25Index(PassageSet(Corpus(docs)))
    gone = frozenset({"z0", "z1", "z2", "z3"})
    before = [p.source_id for p, _ in index.search(**top)]  # type: ignore[arg-type]
    after = [p.source_id for p, _ in index.search(**top, exclude_sources=gone)]  # type: ignore[arg-type]
    assert not set(before) & gone  # nothing revoked was in the result...
    assert before != after  # ...yet the result changes
    params = BM25Params(query="merger layoff", top_k=1, entity=None)
    assert BM25Operator(index).access_dependencies(params, "pub", gone) == gone  # so we rerun
