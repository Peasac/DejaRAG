"""Reuse across revocations for engines with independent scores (`scores_independent=True`).

The claim (Executor._resolve_by_basis): a top-k result computed while sources A were revoked is
still exact under revoked set B if A <= B and none of its sources are in B. Checked here by a
randomized differential test against fresh searches, field for field, plus targeted cases and a
counterexample showing why the flag must be opt-in (BM25-style scores break the claim)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from dejarag import AccessPolicy, ExternalRetriever, Hit, IncrementalSearch, SearchRequest

SCOPE = "docs"


class VectorEngine:
    """Exact (brute-force) dot-product search: each score depends only on query and document."""

    def __init__(self, docs: dict[str, list[float]], queries: dict[str, list[float]]) -> None:
        self.docs, self.queries = docs, queries
        self.calls = 0

    def __call__(self, req: SearchRequest) -> Sequence[Hit]:
        self.calls += 1
        q = self.queries[req.query]
        hits = [
            Hit(
                source_id=d,
                source_version="v1",
                text=f"text of {d}",
                score=round(sum(a * b for a, b in zip(q, v, strict=True)), 9),
            )
            for d, v in self.docs.items()
            if d not in req.exclude_sources
        ]
        hits.sort(key=lambda h: (-h.score, h.source_id))
        return hits[: req.top_k]


def _world(seed: int, n_docs: int = 24, n_queries: int = 6, dim: int = 4) -> VectorEngine:
    rng = random.Random(seed)
    docs = {f"d{i:02d}": [rng.gauss(0, 1) for _ in range(dim)] for i in range(n_docs)}
    queries = {f"q{j}": [rng.gauss(0, 1) for _ in range(dim)] for j in range(n_queries)}
    return VectorEngine(docs, queries)


def _policy(revoked: set[str]) -> AccessPolicy:
    p = AccessPolicy()
    p.grant("alice", SCOPE)
    for s in revoked:
        p.revoke_source(SCOPE, s)
    return p


def _snapshot(r: object) -> tuple[object, ...]:
    ev = r.evidence  # type: ignore[attr-defined]
    per = r.per_query  # type: ignore[attr-defined]
    return (
        tuple(e.evidence_id for e in ev),
        tuple((q, tuple(e.evidence_id for e in v)) for q, v in per.items()),
        tuple(r.text(e) for e in ev),  # type: ignore[attr-defined]
    )


@pytest.mark.parametrize("seed", range(12))
def test_randomized_sequences_match_fresh_search_exactly(seed: int) -> None:
    rng = random.Random(1000 + seed)
    engine, coarse_engine = _world(seed), _world(seed)
    policy = _policy(set())
    fine = IncrementalSearch(
        [ExternalRetriever("v", engine, data_version="1", scores_independent=True)], policy
    )
    coarse = IncrementalSearch([ExternalRetriever("v", coarse_engine, data_version="1")], policy)
    revoked: set[str] = set()
    for _ in range(25):
        event = rng.random()
        if event < 0.45:
            visible = sorted(set(engine.docs) - revoked)
            if visible:
                s = rng.choice(visible)
                revoked.add(s)
                policy.revoke_source(SCOPE, s)
        elif event < 0.65 and revoked:
            s = rng.choice(sorted(revoked))
            revoked.discard(s)
            policy.restore_source(SCOPE, s)
        queries = rng.sample(sorted(engine.queries), rng.randint(1, 4))
        top_k = rng.choice([1, 3, 5])
        before_fine, before_coarse = engine.calls, coarse_engine.calls
        got = fine.search_sync(queries, principal="alice", scope=SCOPE, top_k=top_k)
        coarse.search_sync(queries, principal="alice", scope=SCOPE, top_k=top_k)
        fresh_engine = _world(seed)
        fresh = IncrementalSearch(
            [ExternalRetriever("v", fresh_engine, data_version="1", scores_independent=True)],
            _policy(revoked),
        ).search_sync(queries, principal="alice", scope=SCOPE, top_k=top_k)
        assert _snapshot(got) == _snapshot(fresh)
        assert not {e.source_id for e in got.evidence} & revoked
        assert engine.calls - before_fine <= coarse_engine.calls - before_coarse
    assert engine.calls <= coarse_engine.calls


def test_saves_searches_over_coarse_mode_overall() -> None:
    fine_total = coarse_total = 0
    for seed in range(12):
        rng = random.Random(1000 + seed)
        engine, coarse_engine = _world(seed), _world(seed)
        policy = _policy(set())
        fine = IncrementalSearch(
            [ExternalRetriever("v", engine, data_version="1", scores_independent=True)], policy
        )
        coarse = IncrementalSearch(
            [ExternalRetriever("v", coarse_engine, data_version="1")], policy
        )
        queries = sorted(engine.queries)
        for _ in range(10):
            policy.revoke_source(SCOPE, rng.choice(sorted(engine.docs)))
            fine.search_sync(queries, principal="alice", scope=SCOPE, top_k=3)
            coarse.search_sync(queries, principal="alice", scope=SCOPE, top_k=3)
        fine_total += engine.calls
        coarse_total += coarse_engine.calls
    assert fine_total < coarse_total


def _three_doc_setup() -> tuple[VectorEngine, AccessPolicy, IncrementalSearch]:
    docs = {"a": [1.0, 0.0], "b": [0.9, 0.1], "c": [0.0, 1.0], "d": [0.1, 0.9]}
    engine = VectorEngine(docs, {"x": [1.0, 0.0], "y": [0.0, 1.0]})
    policy = _policy(set())
    inc = IncrementalSearch(
        [ExternalRetriever("v", engine, data_version="1", scores_independent=True)], policy
    )
    return engine, policy, inc


def test_revoking_a_source_outside_every_result_costs_nothing() -> None:
    engine, policy, inc = _three_doc_setup()
    inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)  # x->a, y->c
    policy.revoke_source(SCOPE, "b")
    r = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)
    assert (r.searches_run, r.searches_reused) == (0, 2)
    assert engine.calls == 2


def test_revoking_a_source_in_one_result_reruns_only_that_search() -> None:
    _, policy, inc = _three_doc_setup()
    inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)
    policy.revoke_source(SCOPE, "a")
    r = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)
    assert (r.searches_run, r.searches_reused) == (1, 1)
    assert r.per_query["x"][0].source_id == "b"


def test_restoring_reruns_unless_an_earlier_exact_result_exists() -> None:
    _, policy, inc = _three_doc_setup()
    policy.revoke_source(SCOPE, "a")
    inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)  # computed with a revoked
    policy.restore_source(SCOPE, "a")
    r = inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    assert r.searches_run == 1  # a might rank in again (and does)
    assert r.per_query["x"][0].source_id == "a"
    policy.revoke_source(SCOPE, "c")
    policy.revoke_source(SCOPE, "a")
    policy.restore_source(SCOPE, "a")
    # The result computed with nothing revoked is still exact with only c revoked.
    r = inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    assert r.searches_run == 0 and r.per_query["x"][0].source_id == "a"


def test_merged_output_is_reused_when_all_steps_are() -> None:
    _, policy, inc = _three_doc_setup()
    first = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=2)
    policy.revoke_source(SCOPE, "zzz-not-in-any-result")
    again = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=2)
    assert again.searches_run == 0
    assert _snapshot(again) == _snapshot(first)


def test_basis_survives_a_restart_and_eviction(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    engine, policy, _ = _three_doc_setup()
    with IncrementalSearch(
        [ExternalRetriever("v", engine, data_version="1", scores_independent=True)],
        policy,
        store=path,
    ) as inc:
        inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)
    policy.revoke_source(SCOPE, "b")
    with IncrementalSearch(
        [ExternalRetriever("v", engine, data_version="1", scores_independent=True)],
        policy,
        store=path,
        max_cached_per_scope=1,
    ) as inc:
        r = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)
        assert r.searches_run == 0
        r = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)  # after eviction
        assert [e.source_id for e in r.evidence] == ["a", "c"]


def test_flag_and_domain_are_exclusive() -> None:
    engine, _, _ = _three_doc_setup()
    with pytest.raises(ValueError):
        ExternalRetriever(
            "v", engine, data_version="1", scores_independent=True, domain=lambda q, s: frozenset()
        )


class Bm25LikeEngine:
    """Scores depend on how many *visible* documents contain each term (like BM25's IDF)."""

    def __init__(self, docs: dict[str, str]) -> None:
        self.docs = docs

    def __call__(self, req: SearchRequest) -> Sequence[Hit]:
        visible = {d: t.split() for d, t in self.docs.items() if d not in req.exclude_sources}
        n = len(visible)
        hits = []
        for d, words in visible.items():
            s = 0.0
            for term in req.query.split():
                df = sum(term in w for w in visible.values())
                if term in words:
                    s += math.log((n + 1) / df)
            if s > 0:
                hits.append(Hit(source_id=d, source_version="v1", text=" ".join(words), score=s))
        hits.sort(key=lambda h: (-h.score, h.source_id))
        return hits[: req.top_k]


def test_counterexample_bm25_style_scores_must_not_use_the_flag() -> None:
    """Revoking a document outside the result changes term statistics and so the ranking:
    claiming scores_independent here would give a result different from a fresh search."""
    docs = {
        "p": "alpha",
        "q": "beta",
        "r": "beta",
        "s": "beta",
        "t": "alpha",
    }
    query, k = "alpha beta", 1
    policy = _policy(set())
    wrong = IncrementalSearch(
        [ExternalRetriever("b", Bm25LikeEngine(docs), data_version="1", scores_independent=True)],
        policy,
    )
    before = wrong.search_sync([query], principal="alice", scope=SCOPE, top_k=k)
    assert before.evidence[0].source_id == "p"  # alpha is rarer than beta
    for s in ("q", "r"):  # outside the result
        policy.revoke_source(SCOPE, s)
    reused = wrong.search_sync([query], principal="alice", scope=SCOPE, top_k=k)
    fresh = IncrementalSearch(
        [ExternalRetriever("b", Bm25LikeEngine(docs), data_version="1")], _policy({"q", "r"})
    ).search_sync([query], principal="alice", scope=SCOPE, top_k=k)
    assert reused.searches_run == 0
    assert reused.evidence[0].source_id == "p"
    assert fresh.evidence[0].source_id == "s"  # now beta is the rarer term
