"""Embedder interface (vendor-neutral) and a deterministic hashing embedder.

`HashingEmbedder` is feature hashing over character n-grams. It is deterministic and needs no
model download, which makes it suitable for tests and as a lexical-ish dense baseline. It is
NOT a semantic model; do not report it as one. A real model (e.g. BGE) plugs in behind the same
`Embedder` protocol and must expose a `model_version` that changes whenever its weights,
tokenizer or pooling change.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import sqlite3
import unicodedata
from array import array
from collections.abc import Sequence
from typing import Protocol

Vector = tuple[float, ...]


class Embedder(Protocol):
    @property
    def model_version(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> list[Vector]: ...


class EmbeddingError(ValueError):
    pass


def l2_normalize(v: Sequence[float]) -> Vector:
    if any(not math.isfinite(x) for x in v):
        raise EmbeddingError("embedding contains non-finite values")
    n = math.sqrt(math.fsum(x * x for x in v))
    return tuple(0.0 for _ in v) if n == 0 else tuple(x / n for x in v)


def check_vectors(vectors: Sequence[Sequence[float]], *, count: int, dim: int) -> list[Vector]:
    if len(vectors) != count:
        raise EmbeddingError(f"expected {count} vectors, got {len(vectors)}")
    out: list[Vector] = []
    for v in vectors:
        if len(v) != dim:
            raise EmbeddingError(f"expected dim {dim}, got {len(v)}")
        out.append(l2_normalize(v))
    return out


class HashingEmbedder:
    def __init__(self, *, dim: int = 256, ngram: int = 3) -> None:
        if dim < 8 or ngram < 1:
            raise ValueError("bad embedder configuration")
        self._dim = dim
        self.ngram = ngram

    @property
    def model_version(self) -> str:
        return f"hashing-char{self.ngram}-d{self._dim}-v1"

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> Vector:
        t = " " + " ".join(unicodedata.normalize("NFC", text).casefold().split()) + " "
        counts = [0] * self._dim
        for i in range(max(0, len(t) - self.ngram + 1)):
            h = int.from_bytes(
                hashlib.blake2b(t[i : i + self.ngram].encode(), digest_size=8).digest(), "big"
            )
            counts[h % self._dim] += 1 if (h >> 63) & 1 else -1
        return l2_normalize([float(c) for c in counts])

    async def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed_one(t) for t in texts]


class CachedEmbedder:
    """Persistent cache in front of any embedder, keyed by (model_version, sha256(text)).

    Embedding a large corpus with a real model is slow, and GPU inference is not guaranteed to
    be bit-identical across runs; serving stored vectors makes repeated builds identical.
    `model_version` is the inner embedder's, so a different model never hits these rows.
    """

    def __init__(self, inner: Embedder, path: str) -> None:
        self.inner = inner
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors (model TEXT NOT NULL, text_sha TEXT NOT NULL, "
            "dim INTEGER NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (model, text_sha))"
        )
        self._conn.commit()
        self._lock = asyncio.Lock()

    @property
    def model_version(self) -> str:
        return self.inner.model_version

    @property
    def dim(self) -> int:
        return self.inner.dim

    def _lookup(self, shas: list[str]) -> dict[str, Vector]:
        out: dict[str, Vector] = {}
        for i in range(0, len(shas), 500):
            chunk = shas[i : i + 500]
            rows = self._conn.execute(
                f"SELECT text_sha, dim, vec FROM vectors WHERE model = ? AND text_sha IN "
                f"({','.join('?' * len(chunk))})",
                [self.model_version, *chunk],
            ).fetchall()
            for sha, dim, blob in rows:
                out[sha] = tuple(array("f", blob)) if dim == self.dim else ()
        return {k: v for k, v in out.items() if v}

    def _store(self, items: list[tuple[str, Vector]]) -> None:
        self._conn.executemany(
            "INSERT OR IGNORE INTO vectors VALUES (?, ?, ?, ?)",
            [(self.model_version, sha, len(v), array("f", v).tobytes()) for sha, v in items],
        )
        self._conn.commit()

    async def embed(self, texts: Sequence[str]) -> list[Vector]:
        shas = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        async with self._lock:
            have = await asyncio.to_thread(self._lookup, sorted(set(shas)))
        missing = sorted({s: t for s, t in zip(shas, texts, strict=True) if s not in have}.items())
        if missing:
            vecs = await self.inner.embed([t for _, t in missing])
            if len(vecs) != len(missing):
                raise EmbeddingError(f"expected {len(missing)} vectors, got {len(vecs)}")
            # Stored as float32 and re-read, so a fresh result equals every later cache hit.
            fresh = [(s, tuple(array("f", v))) for (s, _), v in zip(missing, vecs, strict=True)]
            async with self._lock:
                await asyncio.to_thread(self._store, fresh)
            have.update(fresh)
        return [have[s] for s in shas]

    def close(self) -> None:
        self._conn.close()
