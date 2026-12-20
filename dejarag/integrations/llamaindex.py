"""LlamaIndex adapters (`pip install "dejarag[llamaindex]"`).

Index -> DejaRAG:

    search = from_llamaindex(index, "docs", data_version="index-v1", source_key="source")

DejaRAG -> LlamaIndex retriever, for query engines:

    retriever = DejaRAGLlamaRetriever(inc, principal=user_id, scope=team)
    nodes = retriever.retrieve("aws disaster recovery")

Removed documents are excluded inside the vector store's search with a standard
`MetadataFilters` NIN filter on `source_key`. A vector store that does not support NIN raises
instead of returning unfiltered results. If one index holds several scopes, pass `scope_key`
so each search is also restricted to `request.access_scope`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

from dejarag.canonical import sha256_hex
from dejarag.incremental import IncrementalSearch, SearchResult
from dejarag.operators.external import (
    ExternalRetriever,
    Hit,
    RetrieverContractError,
    SearchRequest,
)


def _filters(req: SearchRequest, source_key: str, scope_key: str | None) -> MetadataFilters | None:
    parts: list[MetadataFilter] = []
    if req.exclude_sources:
        parts.append(
            MetadataFilter(
                key=source_key, value=sorted(req.exclude_sources), operator=FilterOperator.NIN
            )
        )
    if req.only_sources is not None:
        parts.append(
            MetadataFilter(
                key=source_key, value=sorted(req.only_sources), operator=FilterOperator.IN
            )
        )
    if scope_key is not None:
        parts.append(
            MetadataFilter(key=scope_key, value=req.access_scope, operator=FilterOperator.EQ)
        )
    return MetadataFilters(filters=parts) if parts else None


def from_llamaindex(
    index: Any,
    retriever_id: str,
    *,
    data_version: str,
    source_key: str = "source",
    scope_key: str | None = None,
    version_key: str | None = None,
    start_key: str = "start_char_idx",
    model_version: str | None = None,
    retriever_kwargs: dict[str, Any] | None = None,
    scores_independent: bool = False,
    timeout_s: float = 30.0,
) -> ExternalRetriever:
    """Wrap a LlamaIndex index (anything with `as_retriever`) as a DejaRAG search step.

    - `source_key`: node metadata field holding the document id (the unit you revoke).
    - `scope_key`: node metadata field holding the scope, if one index holds several.
    - `version_key`: metadata field with a document version; if None, the text's hash.
    - Scores are taken as higher-is-better (similarity), as LlamaIndex vector retrievers return.
    - `scores_independent`: see `ExternalRetriever`. Only for exact search (e.g. the default
      SimpleVectorStore); not for approximate indexes.
    """
    extra = dict(retriever_kwargs or {})

    async def search(req: SearchRequest) -> Sequence[Hit]:
        retriever = index.as_retriever(
            similarity_top_k=req.top_k,
            filters=_filters(req, source_key, scope_key),
            **extra,
        )
        found = await retriever.aretrieve(req.query)
        hits = []
        for nws in found:
            node = nws.node
            meta = node.metadata or {}
            sid = meta.get(source_key)
            if not isinstance(sid, str) or not sid:
                raise RetrieverContractError(
                    f"{retriever_id}: node without a string metadata[{source_key!r}]"
                )
            if scope_key is not None and meta.get(scope_key) != req.access_scope:
                raise RetrieverContractError(f"{retriever_id}: node from another scope")
            text = node.get_content()
            version = meta.get(version_key) if version_key else None
            start = getattr(node, start_key, None)
            if start is None:
                start = meta.get(start_key, 0)
            if nws.score is None:
                raise RetrieverContractError(f"{retriever_id}: node without a score")
            hits.append(
                Hit(
                    source_id=sid,
                    source_version=str(version) if version is not None else sha256_hex(text)[:16],
                    text=text,
                    score=float(nws.score),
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


def to_nodes(result: SearchResult) -> list[NodeWithScore]:
    """DejaRAG evidence as LlamaIndex nodes (text plus provenance in metadata)."""
    out = []
    for e in result.evidence:
        text = result.text(e)
        if text is None:
            raise RuntimeError(f"no passage text for evidence {e.evidence_id}")
        node = TextNode(
            text=text,
            id_=e.evidence_id,
            metadata={
                "source": e.source_id,
                "source_version": e.source_version,
                "start": e.span.start,
                "end": e.span.end,
                "evidence_id": e.evidence_id,
            },
        )
        out.append(NodeWithScore(node=node, score=e.score))
    return out


class DejaRAGLlamaRetriever(BaseRetriever):
    """A LlamaIndex retriever backed by an IncrementalSearch, for one principal and scope.
    Pass `split` (str -> subqueries) if your app decomposes questions; each subquery is
    cached separately."""

    def __init__(
        self,
        search: IncrementalSearch,
        *,
        principal: str,
        scope: str,
        top_k: int = 5,
        split: Callable[[str], list[str]] | None = None,
    ) -> None:
        super().__init__()
        self._search = search
        self._principal = principal
        self._scope = scope
        self._top_k = top_k
        self._split = split

    def _queries(self, q: QueryBundle) -> list[str]:
        return self._split(q.query_str) if self._split is not None else [q.query_str]

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        r = self._search.search_sync(
            self._queries(query_bundle),
            principal=self._principal,
            scope=self._scope,
            top_k=self._top_k,
        )
        return to_nodes(r)

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        r = await self._search.search(
            self._queries(query_bundle),
            principal=self._principal,
            scope=self._scope,
            top_k=self._top_k,
        )
        return to_nodes(r)
