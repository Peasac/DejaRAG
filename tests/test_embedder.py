"""Real-embedder plumbing (no network): the persistent vector cache and the Ollama /api/embed
client against the in-process fake server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from test_ollama_client import _read_request, _response, _serve

from deltaquery.evidence.corpus import PassageSet
from deltaquery.llm.ollama import OllamaEmbedder
from deltaquery.operators.dense import DenseIndex
from deltaquery.operators.embedding import CachedEmbedder, HashingEmbedder


class Counting(HashingEmbedder):
    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.seen: list[str] = []

    async def embed(self, texts: Any) -> list[tuple[float, ...]]:
        self.seen += list(texts)
        return await super().embed(texts)


def test_cache_embeds_each_text_once_and_returns_float32_stable_vectors(tmp_path: Path) -> None:
    inner = Counting(dim=64)
    db = str(tmp_path / "e.sqlite3")
    c = CachedEmbedder(inner, db)
    first = asyncio.run(c.embed(["a", "b", "a"]))
    assert sorted(inner.seen) == ["a", "b"]  # duplicates embedded once
    again = asyncio.run(c.embed(["b", "a"]))
    assert len(inner.seen) == 2 and again == [first[1], first[0]]
    c.close()
    reopened = CachedEmbedder(inner, db)  # persists across processes
    assert asyncio.run(reopened.embed(["a"])) == [first[0]]
    assert len(inner.seen) == 2
    other = CachedEmbedder(Counting(dim=32), db)  # different model_version: no hits
    assert len(asyncio.run(other.embed(["a"]))[0]) == 32
    reopened.close()
    other.close()


def test_cached_index_equals_a_rebuild(tmp_path: Path, passages: PassageSet) -> None:
    db = str(tmp_path / "e.sqlite3")

    q: dict[str, Any] = {"top_k": 5, "entity": "aws", "access_scope": "demo"}

    async def build_and_search() -> list[Any]:
        c = CachedEmbedder(HashingEmbedder(), db)
        try:
            idx = await DenseIndex.build(passages, c, batch_size=7)
            return await idx.search("failover region", **q)
        finally:
            c.close()

    ha, hb = asyncio.run(build_and_search()), asyncio.run(build_and_search())
    assert ha == hb and ha


def test_ollama_embedder_batches_and_pins_digest() -> None:
    calls: list[dict[str, Any]] = []

    async def handler(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        req = await _read_request(r)
        calls.append(req)
        if not req:  # GET /api/tags
            body = {"models": [{"name": "emb", "digest": "d1"}]}
        else:
            body = {"embeddings": [[float(len(t)), 1.0, 0.0] for t in req["input"]]}
        w.write(_response(body))
        await w.drain()
        w.close()

    async def go() -> None:
        server, url = await _serve(handler)
        async with server:
            e = await OllamaEmbedder.connect("emb", base_url=url)
            assert e.dim == 3 and e.model_version == "ollama-embed/emb@d1"
            e.batch_size = 2
            out = await e.embed(["a", "bb", "ccc"])
            assert [v[0] for v in out] == [1.0, 2.0, 3.0]

    asyncio.run(go())
    posts = [c for c in calls if c]
    assert len(posts[0]["input"]) == 1  # dimension probe
    assert sorted(len(c["input"]) for c in posts[1:]) == [1, 2]  # batches of 2, concurrent
    assert all(c["truncate"] is True for c in posts)
    json.dumps(posts)
