"""Library surface for v0.1: callback policies that fail closed, a store that persists across
restarts (with passage text), eviction caps, sync search functions and the sync API, and a core
import that does not need the server extra."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

import dejarag
from dejarag import (
    AccessDenied,
    CallbackPolicy,
    EvidenceStore,
    ExternalRetriever,
    Hit,
    IncrementalSearch,
    PolicyUnavailable,
    RetrieverContractError,
    SearchRequest,
)
from dejarag.canonical import sha256_hex

SCOPE = "docs"
DOCS = {
    "aws-dr": "AWS disaster recovery uses cross region replication",
    "azure-dr": "Azure disaster recovery with site recovery",
    "gcp-dr": "GCP disaster recovery and regional failover",
}
Q_AWS, Q_AZ, Q_GCP = "AWS disaster recovery", "Azure disaster recovery", "GCP disaster recovery"


class SyncEngine:
    """A plain (non-async) search function, scored per document only."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.excluded: list[frozenset[str]] = []

    def __call__(self, req: SearchRequest) -> Sequence[Hit]:
        self.calls.append(req.query)
        self.excluded.append(req.exclude_sources)
        terms = set(req.query.lower().split())
        hits = [
            Hit(
                source_id=d,
                source_version="v1",
                text=t,
                score=float(len(terms & set(t.lower().split()))),
            )
            for d, t in DOCS.items()
            if d not in req.exclude_sources
        ]
        hits = [h for h in hits if h.score > 0]
        hits.sort(key=lambda h: (-h.score, h.source_id))
        return hits[: req.top_k]


def _contains(exc: BaseException, kind: type[BaseException]) -> bool:
    if isinstance(exc, kind):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(_contains(e, kind) for e in exc.exceptions)
    return False


def _allow_alice(principal: str, scope: str) -> bool:
    return principal == "alice" and scope == SCOPE


# -- CallbackPolicy -----------------------------------------------------------------------


def test_callback_policy_grants_only_on_exactly_true() -> None:
    assert CallbackPolicy(lambda p, s: True).can_read("a", "s")
    assert not CallbackPolicy(lambda p, s: 1).can_read("a", "s")  # type: ignore[arg-type,return-value]
    assert not CallbackPolicy(lambda p, s: "yes").can_read("a", "s")  # type: ignore[arg-type,return-value]

    def boom(p: str, s: str) -> bool:
        raise ConnectionError("authz down")

    assert not CallbackPolicy(boom).can_read("a", "s")


def test_callback_policy_errors_refuse_before_any_search() -> None:
    engine = SyncEngine()

    def broken(scope: str) -> list[str]:
        raise TimeoutError("authz timeout")

    inc = IncrementalSearch(
        [ExternalRetriever("docs", engine, data_version="1")],
        CallbackPolicy(_allow_alice, revoked_sources=broken),
    )
    with pytest.raises(PolicyUnavailable):
        inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)
    assert engine.calls == []
    assert issubclass(PolicyUnavailable, AccessDenied)  # callers catching AccessDenied are covered


@pytest.mark.parametrize("bad", ["aws-dr", [""], [None]])
def test_callback_policy_rejects_malformed_revocation_lists(bad: object) -> None:
    policy = CallbackPolicy(_allow_alice, revoked_sources=lambda s: bad)  # type: ignore[arg-type,return-value]
    with pytest.raises(PolicyUnavailable):
        policy.revoked_sources(SCOPE)


def test_callback_denied_principal_is_refused() -> None:
    engine = SyncEngine()
    inc = IncrementalSearch(
        [ExternalRetriever("docs", engine, data_version="1")], CallbackPolicy(_allow_alice)
    )
    with pytest.raises(AccessDenied):
        inc.search_sync([Q_AWS], principal="mallory", scope=SCOPE)
    assert engine.calls == []


def test_callback_revocation_reruns_and_excludes() -> None:
    engine, hidden = SyncEngine(), set[str]()
    inc = IncrementalSearch(
        [ExternalRetriever("docs", engine, data_version="1")],
        CallbackPolicy(_allow_alice, revoked_sources=lambda s: hidden),
    )
    r1 = inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert "aws-dr" in {e.source_id for e in r1.evidence}
    assert (
        inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2).searches_run == 0
    )
    hidden.add("aws-dr")
    r3 = inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE, top_k=2)
    assert r3.searches_run == 2  # no domain given: coarse but safe
    assert "aws-dr" not in {e.source_id for e in r3.evidence}
    assert engine.excluded[-1] == frozenset({"aws-dr"})


def test_revoked_sources_read_once_per_request() -> None:
    """One request sees one view: the callback is not consulted twice (which could disagree)."""
    calls: list[str] = []

    def revoked(scope: str) -> list[str]:
        calls.append(scope)
        return []

    inc = IncrementalSearch(
        [ExternalRetriever("docs", SyncEngine(), data_version="1")],
        CallbackPolicy(_allow_alice, revoked_sources=revoked),
    )
    inc.search_sync([Q_AWS, Q_AZ], principal="alice", scope=SCOPE)
    assert calls == [SCOPE]


# -- persistence, text, eviction -----------------------------------------------------------


def test_file_store_reuses_across_restart_with_text(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    policy = CallbackPolicy(_allow_alice)
    first = SyncEngine()
    with IncrementalSearch(
        [ExternalRetriever("docs", first, data_version="1")], policy, store=path
    ) as inc:
        r1 = inc.search_sync([Q_AWS, Q_AZ], principal="alice", scope=SCOPE)
    # "Restart": new process objects, same file.
    second = SyncEngine()
    with IncrementalSearch(
        [ExternalRetriever("docs", second, data_version="1")], policy, store=path
    ) as inc:
        r2 = inc.search_sync([Q_AWS, Q_AZ], principal="alice", scope=SCOPE)
        assert (r2.searches_run, r2.searches_reused) == (0, 2)
        assert second.calls == []
        assert [e.evidence_id for e in r2.evidence] == [e.evidence_id for e in r1.evidence]
        assert all(r2.text(e) == DOCS[e.source_id] for e in r2.evidence)
        # A new data version after the restart must not reuse the old results.
        inc.retrievers[0].data_version = "2"
        assert inc.search_sync([Q_AWS], principal="alice", scope=SCOPE).searches_run == 1


def test_store_rejects_text_that_does_not_match_its_hash() -> None:
    async def go() -> None:
        store = EvidenceStore()
        await store.put_texts({sha256_hex("a"): "a"})
        with pytest.raises(ValueError):
            await store.put_texts({sha256_hex("a"): "b"})
        assert await store.get_texts([sha256_hex("a"), "missing"]) == {sha256_hex("a"): "a"}
        await store.close()

    asyncio.run(go())


def test_max_cached_per_scope_caps_the_store() -> None:
    engine = SyncEngine()
    inc = IncrementalSearch(
        [ExternalRetriever("docs", engine, data_version="1")],
        CallbackPolicy(_allow_alice),
        max_cached_per_scope=2,
    )
    for q in (Q_AWS, Q_AZ, Q_GCP):
        inc.search_sync([q], principal="alice", scope=SCOPE)
    assert asyncio.run(inc.store.count_artifacts(SCOPE)) <= 2
    # Evicted results are simply searched again, with the same output.
    before = len(engine.calls)
    r = inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)
    assert len(engine.calls) == before + r.searches_run
    assert r.evidence[0].source_id == "aws-dr"


# -- sync API and search functions ---------------------------------------------------------


def test_search_sync_refuses_inside_a_running_loop() -> None:
    inc = IncrementalSearch(
        [ExternalRetriever("docs", SyncEngine(), data_version="1")], CallbackPolicy(_allow_alice)
    )

    async def inside() -> None:
        with pytest.raises(RuntimeError, match="running event loop"):
            inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)

    asyncio.run(inside())


def test_sync_function_must_return_hits() -> None:
    def bad(req: SearchRequest) -> Sequence[Hit]:
        return [{"source_id": "x"}]  # type: ignore[list-item]

    inc = IncrementalSearch(
        [ExternalRetriever("docs", bad, data_version="1")], CallbackPolicy(_allow_alice)
    )
    with pytest.raises(BaseException) as info:
        inc.search_sync([Q_AWS], principal="alice", scope=SCOPE)
    assert _contains(info.value, RetrieverContractError)


def test_async_and_sync_functions_give_identical_evidence() -> None:
    engine = SyncEngine()

    async def as_async(req: SearchRequest) -> Sequence[Hit]:
        return engine(req)

    def run(fn: object) -> list[str]:
        inc = IncrementalSearch(
            [ExternalRetriever("docs", fn, data_version="1")],  # type: ignore[arg-type]
            CallbackPolicy(_allow_alice),
        )
        return [
            e.evidence_id
            for e in inc.search_sync([Q_AWS, Q_GCP], principal="alice", scope=SCOPE).evidence
        ]

    assert run(engine) == run(as_async)


# -- packaging -----------------------------------------------------------------------------


def test_core_import_does_not_need_the_server_extra() -> None:
    code = (
        "import sys, dejarag; "
        "heavy = ('fastapi', 'uvicorn', 'langchain_core', 'llama_index', 'psycopg'); "
        "print(any(m.split('.')[0] in heavy for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
    with open(Path(__file__).parents[1] / "pyproject.toml", "rb") as f:
        assert dejarag.__version__ == tomllib.load(f)["project"]["version"]


# -- several processes sharing one file store -----------------------------------------------


def _worker(path: str, seed: int) -> list[tuple[str, ...]]:
    import random as _random

    rng = _random.Random(seed)
    queries = [Q_AWS, Q_AZ, Q_GCP]
    out = []
    with IncrementalSearch(
        [ExternalRetriever("docs", SyncEngine(), data_version="1")],
        CallbackPolicy(_allow_alice),
        store=path,
        max_cached_per_scope=4,  # evictions race with other processes' reads
    ) as inc:
        for _ in range(25):
            qs = rng.sample(queries, rng.randint(1, 3))
            r = inc.search_sync(qs, principal="alice", scope=SCOPE, top_k=2)
            out.append(tuple(e.evidence_id for e in r.evidence))
            assert all(r.text(e) == DOCS[e.source_id] for e in r.evidence)
    return out


def test_processes_can_share_a_file_store(tmp_path: Path) -> None:
    import multiprocessing as mp

    path = str(tmp_path / "shared.sqlite3")
    with mp.get_context("spawn").Pool(4) as pool:
        results = pool.starmap(_worker, [(path, s) for s in range(4)])
    fresh = IncrementalSearch(
        [ExternalRetriever("docs", SyncEngine(), data_version="1")], CallbackPolicy(_allow_alice)
    )
    expected = {
        qs: tuple(
            e.evidence_id
            for e in fresh.search_sync(list(qs), principal="alice", scope=SCOPE, top_k=2).evidence
        )
        for qs in __import__("itertools").chain.from_iterable(
            __import__("itertools").permutations([Q_AWS, Q_AZ, Q_GCP], n) for n in (1, 2, 3)
        )
    }
    seen = {ids for run in results for ids in run}
    assert seen <= set(expected.values())  # every shared-store result equals a fresh search
