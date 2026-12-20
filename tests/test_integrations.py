"""LangChain and LlamaIndex adapters, offline: in-memory vector stores with a deterministic
word-hash embedding. Checks reuse, exclusion inside the store's search (never after), refusal
without a filter, scope restriction, and both retriever directions."""

from __future__ import annotations

import asyncio
import hashlib
import math
from typing import Any

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("llama_index.core")

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode

from dejarag import (
    AccessPolicy,
    IncrementalSearch,
    RetrieverContractError,
    SearchRequest,
)
from dejarag.integrations.langchain import (
    DejaRAGRetriever,
    callable_filter,
    from_langchain_vectorstore,
    nin_filter,
)
from dejarag.integrations.llamaindex import (
    DejaRAGLlamaRetriever,
    from_llamaindex,
)

SCOPE = "docs"
DOCS = {
    "aws-dr": "aws disaster recovery uses cross region replication",
    "aws-backup": "aws backup and disaster recovery vaults",
    "azure-dr": "azure disaster recovery with site recovery",
    "gcp-dr": "gcp disaster recovery and regional failover",
}
Q_AWS, Q_AZ, Q_GCP = "aws disaster recovery", "azure disaster recovery", "gcp disaster recovery"


def _embed(text: str, dim: int = 64) -> list[float]:
    v = [0.0] * dim
    for w in text.lower().split():
        v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _contains(exc: BaseException, kind: type[BaseException]) -> bool:
    if isinstance(exc, kind):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(_contains(e, kind) for e in exc.exceptions)
    return False


def _policy() -> AccessPolicy:
    p = AccessPolicy()
    p.grant("alice", SCOPE)
    return p


# -- LangChain -------------------------------------------------------------------------------


class WordEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return _embed(text)


class CountingStore(InMemoryVectorStore):
    def __init__(self) -> None:
        super().__init__(WordEmbeddings())
        self.calls: list[tuple[str, Any]] = []

    async def asimilarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        self.calls.append((query, kwargs.get("filter")))
        return await super().asimilarity_search_with_score(query, k=k, **kwargs)


def _lc_store(docs: dict[str, str] = DOCS) -> CountingStore:
    store = CountingStore()
    store.add_documents(
        [Document(page_content=t, metadata={"source": s}) for s, t in docs.items()],
        ids=list(docs),
    )
    return store


def _lc_inc(store: CountingStore, policy: AccessPolicy, **kw: Any) -> IncrementalSearch:
    kw.setdefault("filter_for", callable_filter("source"))
    kw.setdefault("score", "similarity")
    return IncrementalSearch(
        [from_langchain_vectorstore(store, "lc", data_version="1", **kw)], policy
    )


def _sources(r: Any) -> list[str]:
    return [e.source_id for e in r.evidence]


def test_langchain_revision_reuses_and_matches_fresh() -> None:
    store, policy = _lc_store(), _policy()
    inc = _lc_inc(store, policy)
    inc.search_sync([Q_AWS, Q_AZ], principal="alice", scope=SCOPE, top_k=2)
    r2 = inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert (r2.searches_run, r2.searches_reused) == (1, 1)
    assert [q for q, _ in store.calls] == [Q_AWS, Q_AZ, Q_GCP]
    fresh = _lc_inc(_lc_store(), policy).search_sync(
        [Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2
    )
    assert [e.evidence_id for e in r2.evidence] == [e.evidence_id for e in fresh.evidence]
    assert r2.text(r2.evidence[0]) == DOCS[r2.evidence[0].source_id]


def test_langchain_revocation_is_filtered_inside_the_store() -> None:
    store, policy = _lc_store(), _policy()
    inc = _lc_inc(store, policy)
    r1 = inc.search_sync([Q_AWS], principal="alice", scope=SCOPE, top_k=2)
    assert "aws-dr" in _sources(r1)
    policy.revoke_source(SCOPE, "aws-dr")
    r2 = inc.search_sync([Q_AWS], principal="alice", scope=SCOPE, top_k=2)
    assert r2.searches_run == 1
    assert "aws-dr" not in _sources(r2)
    assert len(r2.evidence) == 2  # filtered before ranking: still top_k results
    assert store.calls[-1][1] is not None


def test_langchain_refuses_revocations_without_a_filter() -> None:
    store, policy = _lc_store(), _policy()
    inc = _lc_inc(store, policy, filter_for=None)
    inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)  # nothing revoked: fine
    policy.revoke_source(SCOPE, "aws-dr")
    with pytest.raises(BaseException) as info:
        inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)
    assert _contains(info.value, RetrieverContractError)


def test_langchain_requires_source_metadata() -> None:
    store = CountingStore()
    store.add_documents([Document(page_content="aws disaster recovery", metadata={})], ids=["x"])
    inc = _lc_inc(store, _policy())
    with pytest.raises(BaseException) as info:
        inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)
    assert _contains(info.value, RetrieverContractError)


def test_langchain_score_kind_sets_the_ranking() -> None:
    """Declaring similarity scores as distances reverses the order: the choice is required."""
    policy = _policy()
    right = _lc_inc(_lc_store(), policy).search_sync([Q_AZ], principal="alice", scope=SCOPE)
    wrong = _lc_inc(_lc_store(), policy, score="distance").search_sync(
        [Q_AZ], principal="alice", scope=SCOPE
    )
    assert _sources(right)[0] == "azure-dr"
    assert _sources(wrong)[-1] == "azure-dr"  # the best match is ranked last
    with pytest.raises(ValueError):
        from_langchain_vectorstore(_lc_store(), "lc", data_version="1", score="cosine")


def test_nin_filter_shape() -> None:
    make = nin_filter("doc_id")
    req = SearchRequest("q", 3, SCOPE, frozenset({"b", "a"}))
    assert make(req) == {"doc_id": {"$nin": ["a", "b"]}}
    assert make(SearchRequest("q", 3, SCOPE, frozenset())) is None


def test_langchain_retriever_returns_documents_and_reuses() -> None:
    store, policy = _lc_store(), _policy()
    inc = _lc_inc(store, policy)
    retriever = DejaRAGRetriever(search=inc, principal="alice", scope=SCOPE, top_k=2)
    docs = retriever.invoke(Q_AWS)
    assert docs[0].metadata["source"].startswith("aws")
    assert all(d.page_content == DOCS[d.metadata["source"]] for d in docs)
    assert retriever.invoke(Q_AWS) == docs
    assert len(store.calls) == 1
    adocs = asyncio.run(retriever.ainvoke(Q_AWS))
    assert adocs == docs and len(store.calls) == 1


def test_langchain_retriever_split_caches_subqueries() -> None:
    store, policy = _lc_store(), _policy()
    inc = _lc_inc(store, policy)
    retriever = DejaRAGRetriever(
        search=inc, principal="alice", scope=SCOPE, split=lambda q: q.split(" | ")
    )
    retriever.invoke(f"{Q_AWS} | {Q_AZ}")
    retriever.invoke(f"{Q_AWS} | {Q_GCP}")
    assert [q for q, _ in store.calls] == [Q_AWS, Q_AZ, Q_GCP]


# -- LlamaIndex ------------------------------------------------------------------------------


class WordEmbedding(BaseEmbedding):
    def _get_query_embedding(self, query: str) -> list[float]:
        return _embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return _embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return _embed(text)


def _llama_index(scoped: dict[str, str] | None = None) -> Any:
    nodes = [
        TextNode(
            text=t,
            id_=s,
            metadata={"source": s, "scope": (scoped or {}).get(s, SCOPE)},
        )
        for s, t in DOCS.items()
    ]
    return VectorStoreIndex(nodes, embed_model=WordEmbedding(model_name="words"))


def _llama_inc(index: Any, policy: AccessPolicy, **kw: Any) -> IncrementalSearch:
    return IncrementalSearch([from_llamaindex(index, "li", data_version="1", **kw)], policy)


def test_llamaindex_reuse_and_revocation() -> None:
    policy = _policy()
    inc = _llama_inc(_llama_index(), policy)
    r1 = inc.search_sync([Q_AWS, Q_AZ], principal="alice", scope=SCOPE, top_k=2)
    assert _sources(r1)[0].startswith("aws")
    r2 = inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert (r2.searches_run, r2.searches_reused) == (1, 1)
    policy.revoke_source(SCOPE, "aws-dr")
    r3 = inc.search_sync([Q_AWS], principal="alice", scope=SCOPE, top_k=2)
    assert r3.searches_run == 1
    assert "aws-dr" not in _sources(r3) and len(r3.evidence) == 2
    fresh = _llama_inc(_llama_index(), policy).search_sync(
        [Q_AWS], principal="alice", scope=SCOPE, top_k=2
    )
    assert [e.evidence_id for e in r3.evidence] == [e.evidence_id for e in fresh.evidence]


def test_llamaindex_scope_key_restricts_results() -> None:
    policy = _policy()
    policy.grant("alice", "other")
    index = _llama_index(scoped={"aws-backup": "other"})
    inc = _llama_inc(index, policy, scope_key="scope")
    r = inc.search_sync([Q_AWS], principal="alice", scope=SCOPE, top_k=3)
    assert "aws-backup" not in _sources(r)
    r_other = inc.search_sync([Q_AWS], principal="alice", scope="other", top_k=3)
    assert _sources(r_other) == ["aws-backup"]


def test_llamaindex_retriever_returns_nodes() -> None:
    inc = _llama_inc(_llama_index(), _policy())
    retriever = DejaRAGLlamaRetriever(inc, principal="alice", scope=SCOPE, top_k=2)
    nodes = retriever.retrieve(Q_AWS)
    assert nodes and all(n.node.get_content() == DOCS[n.node.metadata["source"]] for n in nodes)
    again = asyncio.run(retriever.aretrieve(Q_AWS))
    assert [n.node.node_id for n in again] == [n.node.node_id for n in nodes]


def test_langchain_scores_independent_skips_unaffected_searches() -> None:
    """InMemoryVectorStore is exact brute-force cosine search, so the flag is valid there."""
    store, policy = _lc_store(), _policy()
    inc = _lc_inc(store, policy, scores_independent=True)
    inc.search_sync([Q_AZ, Q_GCP], principal="alice", scope=SCOPE, top_k=1)
    policy.revoke_source(SCOPE, "aws-backup")  # not in either result
    r = inc.search_sync([Q_AZ, Q_GCP], principal="alice", scope=SCOPE, top_k=1)
    assert r.searches_run == 0
    fresh = _lc_inc(_lc_store(), policy, scores_independent=True).search_sync(
        [Q_AZ, Q_GCP], principal="alice", scope=SCOPE, top_k=1
    )
    assert [e.evidence_id for e in r.evidence] == [e.evidence_id for e in fresh.evidence]


NEW_DOC = {"aws-dr-2": "aws disaster recovery"}


def test_langchain_apply_update_patches_with_only_sources() -> None:
    store, policy = _lc_store(), _policy()
    retriever = from_langchain_vectorstore(
        store,
        "lc",
        data_version="1",
        filter_for=callable_filter("source"),
        score="similarity",
        scores_independent=True,
    )
    inc = IncrementalSearch([retriever], policy)
    inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    store.add_documents(
        [Document(page_content=t, metadata={"source": s}) for s, t in NEW_DOC.items()],
        ids=list(NEW_DOC),
    )
    retriever.apply_update("2", NEW_DOC)
    r = inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert (r.searches_run, r.searches_patched) == (0, 2)
    fresh_store = _lc_store({**DOCS, **NEW_DOC})
    fresh = IncrementalSearch(
        [
            from_langchain_vectorstore(
                fresh_store,
                "lc",
                data_version="2",
                filter_for=callable_filter("source"),
                score="similarity",
                scores_independent=True,
            )
        ],
        policy,
    ).search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert [e.evidence_id for e in r.evidence] == [e.evidence_id for e in fresh.evidence]
    assert "aws-dr-2" in _sources(r)


def test_nin_filter_adds_in_for_only_sources() -> None:
    req = SearchRequest("q", 3, SCOPE, frozenset({"a"}), only_sources=frozenset({"b", "c"}))
    assert nin_filter("source")(req) == {
        "$and": [{"source": {"$nin": ["a"]}}, {"source": {"$in": ["b", "c"]}}]
    }


def test_llamaindex_apply_update_patches_with_only_sources() -> None:
    policy = _policy()
    index = _llama_index()
    retriever = from_llamaindex(index, "li", data_version="1", scores_independent=True)
    inc = IncrementalSearch([retriever], policy)
    inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    index.insert_nodes(
        [
            TextNode(text=t, id_=s, metadata={"source": s, "scope": SCOPE})
            for s, t in NEW_DOC.items()
        ]
    )
    retriever.apply_update("2", NEW_DOC)
    r = inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert (r.searches_run, r.searches_patched) == (0, 2)
    assert "aws-dr-2" in _sources(r)
