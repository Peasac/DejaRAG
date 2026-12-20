"""LangChain adapters (`pip install "dejarag[langchain]"`).

Vector store -> DejaRAG:

    search = from_langchain_vectorstore(
        vectorstore, "docs", data_version="index-v1",
        score="distance",                  # what your store returns; see below
        filter_for=nin_filter("source"),   # Chroma, PGVector, Pinecone, Mongo-style filters
    )

DejaRAG -> LangChain retriever, for use in chains:

    retriever = DejaRAGRetriever(search=inc, principal=user_id, scope=team)
    docs = retriever.invoke("aws disaster recovery")

Removed documents must be excluded *inside* the vector store's search (its filter), so the store
ranks only what the user may see. The filter format is store-specific, so you pass
`filter_for(request) -> filter`. If a request has sources to exclude and there is no filter, the
adapter refuses (RetrieverContractError) instead of filtering afterwards. The filter must also
restrict results to `request.access_scope` if one store holds several scopes: DejaRAG cannot
check that.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict

from dejarag.canonical import sha256_hex
from dejarag.incremental import IncrementalSearch, SearchResult
from dejarag.operators.external import (
    ExternalRetriever,
    Hit,
    RetrieverContractError,
    SearchRequest,
)

FilterFor = Callable[[SearchRequest], Any]


def nin_filter(source_key: str = "source") -> FilterFor:
    """`{source_key: {"$nin": [...]}}`: the Mongo-style filter used by Chroma, PGVector,
    Pinecone, MongoDB Atlas and others (plus `$in` when only some sources may be searched).
    Returns None when nothing is restricted."""

    def make(req: SearchRequest) -> Any:
        parts = []
        if req.exclude_sources:
            parts.append({source_key: {"$nin": sorted(req.exclude_sources)}})
        if req.only_sources is not None:
            parts.append({source_key: {"$in": sorted(req.only_sources)}})
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else {"$and": parts}

    return make


def callable_filter(source_key: str = "source") -> FilterFor:
    """A `Document -> bool` predicate, for stores that take one (e.g. InMemoryVectorStore)."""

    def make(req: SearchRequest) -> Any:
        if not req.exclude_sources and req.only_sources is None:
            return None
        excluded = frozenset(req.exclude_sources)
        only = req.only_sources

        def keep(doc: Any) -> bool:
            src = doc.metadata.get(source_key)
            return src not in excluded and (only is None or src in only)

        return keep

    return make


def from_langchain_vectorstore(
    vectorstore: VectorStore,
    retriever_id: str,
    *,
    data_version: str,
    score: str,
    filter_for: FilterFor | None = None,
    source_key: str = "source",
    version_key: str | None = None,
    start_key: str = "start_index",
    model_version: str | None = None,
    scores_independent: bool = False,
    timeout_s: float = 30.0,
) -> ExternalRetriever:
    """Wrap a LangChain vector store as a DejaRAG search step.

    - `source_key`: metadata field holding the document id (the unit you revoke).
    - `version_key`: metadata field holding a document version; if None, the chunk text's
      hash is used, so any edit to the text counts as a new version.
    - `start_key`: metadata field with the chunk's character offset in its document (set by
      text splitters with `add_start_index=True`); 0 if absent.
    - `score` (required, because DejaRAG orders results by it and a wrong choice silently
      reverses the ranking):
        - "distance": the store's `similarity_search_with_score` returns lower-is-better
          values (Chroma, FAISS and PGVector by default); they are negated.
        - "similarity": it returns higher-is-better values (e.g. InMemoryVectorStore).
        - "relevance": use `similarity_search_with_relevance_scores` (0..1, higher is
          better), for stores that implement it.
    - `scores_independent`: see `ExternalRetriever`. Only for exact search (e.g.
      InMemoryVectorStore, FAISS with a flat index); not for HNSW-based stores such as Chroma.
    """
    if score not in ("relevance", "similarity", "distance"):
        raise ValueError("score must be 'relevance', 'similarity' or 'distance'")

    async def search(req: SearchRequest) -> Sequence[Hit]:
        flt = filter_for(req) if filter_for is not None else None
        if (req.exclude_sources or req.only_sources is not None) and flt is None:
            raise RetrieverContractError(
                f"{retriever_id}: sources are restricted but no filter_for was given; refusing "
                "to filter after ranking"
            )
        kwargs: dict[str, Any] = {} if flt is None else {"filter": flt}
        if score == "relevance":
            pairs = await vectorstore.asimilarity_search_with_relevance_scores(
                req.query, k=req.top_k, **kwargs
            )
        else:
            pairs = await vectorstore.asimilarity_search_with_score(
                req.query, k=req.top_k, **kwargs
            )
        hits = []
        for doc, s in pairs:
            meta = doc.metadata or {}
            sid = meta.get(source_key)
            if not isinstance(sid, str) or not sid:
                raise RetrieverContractError(
                    f"{retriever_id}: document without a string metadata[{source_key!r}]"
                )
            version = meta.get(version_key) if version_key else None
            start = meta.get(start_key, 0)
            hits.append(
                Hit(
                    source_id=sid,
                    source_version=str(version)
                    if version is not None
                    else sha256_hex(doc.page_content)[:16],
                    text=doc.page_content,
                    score=-float(s) if score == "distance" else float(s),
                    start=int(start) if isinstance(start, int) and start >= 0 else 0,
                )
            )
        return hits

    return ExternalRetriever(
        retriever_id,
        search,
        data_version=data_version,
        model_version=model_version,
        scores_independent=scores_independent,
        timeout_s=timeout_s,
    )


def to_documents(result: SearchResult) -> list[Document]:
    """DejaRAG evidence as LangChain Documents (text plus provenance in metadata)."""
    docs = []
    for e in result.evidence:
        text = result.text(e)
        if text is None:
            raise RuntimeError(f"no passage text for evidence {e.evidence_id}")
        docs.append(
            Document(
                page_content=text,
                id=e.evidence_id,
                metadata={
                    "source": e.source_id,
                    "source_version": e.source_version,
                    "start": e.span.start,
                    "end": e.span.end,
                    "score": e.score,
                    "evidence_id": e.evidence_id,
                },
            )
        )
    return docs


class DejaRAGRetriever(BaseRetriever):
    """A LangChain retriever backed by an IncrementalSearch, for one principal and scope.

    A LangChain query is one string. Reuse happens when the same (sub)query recurs, so pass
    `split` (str -> list of subqueries) if your app decomposes questions; each subquery is
    cached separately.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    search: IncrementalSearch
    principal: str
    scope: str
    top_k: int = 5
    split: Callable[[str], list[str]] | None = None

    def _queries(self, query: str) -> list[str]:
        return self.split(query) if self.split is not None else [query]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        r = self.search.search_sync(
            self._queries(query), principal=self.principal, scope=self.scope, top_k=self.top_k
        )
        return to_documents(r)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        r = await self.search.search(
            self._queries(query), principal=self.principal, scope=self.scope, top_k=self.top_k
        )
        return to_documents(r)
