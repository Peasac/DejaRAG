"""PostgreSQL store: behaviour that the SQLite-only tests check with SQLite SQL, plus several
servers sharing one database. Runs only with DEJARAG_TEST_POSTGRES_URL set; the rest of the
suite then also runs against PostgreSQL (see conftest.py)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from conftest import (
    POSTGRES_URL,
    PRINCIPAL,
    SCOPE,
    drop_postgres_schemas,
    make_rig,
    new_postgres_schema,
    postgres_schema_url,
    retrieve,
)
from test_acceptance import content

from dejarag.evidence.store import DeterminismViolation, EvidenceStore
from dejarag.operators.bm25 import BM25Index
from dejarag.runtime.models import Plan

pytestmark = pytest.mark.skipif(
    POSTGRES_URL is None, reason="set DEJARAG_TEST_POSTGRES_URL to test the PostgreSQL store"
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture
def schema_url() -> Iterator[str]:
    """A fresh schema that several stores (or processes) can open by URL."""
    assert POSTGRES_URL is not None
    name = new_postgres_schema(POSTGRES_URL)
    try:
        yield postgres_schema_url(POSTGRES_URL, name)
    finally:
        drop_postgres_schemas(POSTGRES_URL, [name])


def test_postgres_rows_are_immutable(index: BM25Index) -> None:
    import psycopg

    rig = make_rig(index)
    assert rig.store._postgres
    plan = Plan(nodes=(retrieve("A", index, "aws"),), output_id="A")
    art = run(rig.executor.execute(plan, principal=PRINCIPAL)).output
    conn = rig.store._raw_connection_for_tests()
    for sql in (
        "UPDATE evidence SET score = '0.0'",
        f"UPDATE artifacts SET artifact_hash = 'x' WHERE signature = '{art.signature}'",
    ):
        with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
            conn.execute(sql)


def test_postgres_buffered_touches_and_eviction(index: BM25Index) -> None:
    rig = make_rig(index)
    plan = Plan(nodes=(retrieve("A", index, "aws"),), output_id="A")
    art = run(rig.executor.execute(plan, principal=PRINCIPAL)).output
    run(rig.executor.execute(plan, principal=PRINCIPAL))  # reuse -> buffered touch
    conn = rig.store._raw_connection_for_tests()

    def hits() -> int:
        row = conn.execute(
            "SELECT hits FROM artifact_usage WHERE signature = %s", (art.signature,)
        ).fetchone()
        return int(row[0])

    assert hits() == 0  # buffered, not yet written
    run(rig.store.flush())
    assert hits() == 1
    assert run(rig.store.evict(scope=SCOPE, max_artifacts=0)) == 1
    assert run(rig.store.count_artifacts(SCOPE)) == 0
    assert run(rig.store.count_evidence()) == 0


def test_postgres_corrupt_row_is_recomputed(index: BM25Index) -> None:
    rig = make_rig(index)
    plan = Plan(nodes=(retrieve("A", index, "aws"),), output_id="A")
    r1 = run(rig.executor.execute(plan, principal=PRINCIPAL))
    conn = rig.store._raw_connection_for_tests()
    conn.execute("DROP TRIGGER evidence_immutable ON evidence")
    conn.execute("UPDATE evidence SET span_end = span_end + 1")  # simulate corruption
    rig.store.clear_memory_cache()
    r2 = run(rig.executor.execute(plan, principal=PRINCIPAL))
    assert r2.executed == {"A"} and [t.reuse_rejected for t in r2.trace] == ["corrupt"]
    assert content(r2.output) == content(r1.output)


def test_two_stores_see_each_others_results(index: BM25Index, schema_url: str) -> None:
    """Two servers on one database: the second reuses what the first stored."""
    plan = Plan(nodes=(retrieve("A", index, "aws"),), output_id="A")
    first = make_rig(index)
    first_store = EvidenceStore(schema_url)
    first.executor.store = first_store
    second = make_rig(index)
    second.executor.store = EvidenceStore(schema_url)
    a = run(first.executor.execute(plan, principal=PRINCIPAL))
    b = run(second.executor.execute(plan, principal=PRINCIPAL))
    assert a.executed == {"A"} and b.reused == {"A"} and second.bm25.calls == []
    assert content(a.output) == content(b.output)


def test_concurrent_writers_of_the_same_step(index: BM25Index, schema_url: str) -> None:
    """Several servers storing the same step at once: no error, one row, same content."""
    plan = Plan(nodes=(retrieve("A", index, "aws"),), output_id="A")
    art = run(make_rig(index).executor.execute(plan, principal=PRINCIPAL)).output
    stores = [EvidenceStore(schema_url) for _ in range(6)]
    errors: list[BaseException] = []
    start = threading.Barrier(len(stores))

    def write(store: EvidenceStore) -> None:
        try:
            start.wait()
            for _ in range(5):
                run(store.put_artifact(art))
                run(store.put_revocation_basis(art.signature, "fam", frozenset({"s1"})))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(s,)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert run(stores[0].count_artifacts()) == 1
    assert run(stores[0].get_artifact(art.signature)) == art
    with pytest.raises(DeterminismViolation):
        run(stores[0].put_revocation_basis(art.signature, "fam", frozenset({"other"})))


def test_eviction_concurrent_with_writes(index: BM25Index, schema_url: str) -> None:
    """One server evicts everything while others write: writes either land whole or are
    evicted whole, never half (no foreign-key errors, no evidence without its artifact)."""
    plans = [
        Plan(nodes=(retrieve("A", index, entity, top_k=k),), output_id="A")
        for entity in ("aws", "azure", "gcp")
        for k in (1, 2, 3)
    ]
    arts = [run(make_rig(index).executor.execute(p, principal=PRINCIPAL)).output for p in plans]
    writers = [EvidenceStore(schema_url) for _ in range(3)]
    evictor = EvidenceStore(schema_url)
    errors: list[BaseException] = []
    done = threading.Event()

    def write(store: EvidenceStore) -> None:
        try:
            for _ in range(10):
                for a in arts:
                    store.clear_memory_cache()
                    run(store.put_artifact(a))
        except BaseException as exc:
            errors.append(exc)

    def evict() -> None:
        try:
            while not done.is_set():
                run(evictor.evict(scope=SCOPE, max_artifacts=0))
        except BaseException as exc:
            errors.append(exc)

    ev = threading.Thread(target=evict)
    ev.start()
    ws = [threading.Thread(target=write, args=(s,)) for s in writers]
    for t in ws:
        t.start()
    for t in ws:
        t.join()
    done.set()
    ev.join()
    assert errors == []
    conn = evictor._raw_connection_for_tests()
    orphans = conn.execute(
        "SELECT COUNT(*) FROM artifacts a WHERE NOT EXISTS"
        " (SELECT 1 FROM artifact_usage u WHERE u.signature = a.signature)"
    ).fetchone()[0]
    assert orphans == 0
    for a in arts:  # whatever survived is complete and exact
        stored = run(evictor.get_artifact(a.signature))
        assert stored is None or stored == a


def _shared_worker(url: str, seed: int) -> list[tuple[str, ...]]:
    from test_library import _worker

    return _worker(url, seed)


def test_processes_share_a_postgres_store(schema_url: str) -> None:
    """Same check as the SQLite multi-process test, with a PostgreSQL URL as the store."""
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(4) as pool:
        results = pool.starmap(_shared_worker, [(schema_url, s) for s in range(4)])
    from itertools import chain, permutations

    from test_library import Q_AWS, Q_AZ, Q_GCP, SyncEngine, _allow_alice
    from test_library import SCOPE as LIB_SCOPE

    from dejarag import CallbackPolicy, ExternalRetriever, IncrementalSearch

    fresh = IncrementalSearch(
        [ExternalRetriever("docs", SyncEngine(), data_version="1")], CallbackPolicy(_allow_alice)
    )
    expected = {
        tuple(
            e.evidence_id
            for e in fresh.search_sync(
                list(qs), principal="alice", scope=LIB_SCOPE, top_k=2
            ).evidence
        )
        for qs in chain.from_iterable(permutations([Q_AWS, Q_AZ, Q_GCP], n) for n in (1, 2, 3))
    }
    seen = {ids for r in results for ids in r}
    assert seen and seen <= expected
