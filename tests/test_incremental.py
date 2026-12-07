"""Bring-your-own-retriever layer: reuse, exactness against a fresh run, revocations, versions,
contract violations and refusals."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import pytest

from deltaquery.evidence.access import AccessDenied, AccessPolicy
from deltaquery.evidence.store import DeterminismViolation
from deltaquery.incremental import IncrementalSearch, SearchResult
from deltaquery.operators.external import (
    ExternalRetriever,
    Hit,
    RetrieverContractError,
    SearchRequest,
)

SCOPE = "docs"
DOCS = {
    "aws-dr": "AWS disaster recovery uses cross region replication",
    "aws-cost": "AWS pricing for backup storage",
    "azure-dr": "Azure disaster recovery with site recovery",
    "gcp-dr": "GCP disaster recovery and regional failover",
    "gcp-net": "GCP network tiers",
}


class Engine:
    """A stand-in search engine. Each document's score depends only on the query and that
    document (no collection statistics), and excluded documents are filtered before ranking."""

    def __init__(self, docs: dict[str, str] = DOCS) -> None:
        self.docs = dict(docs)
        self.calls: list[str] = []

    async def __call__(self, req: SearchRequest) -> Sequence[Hit]:
        self.calls.append(req.query)
        terms = set(req.query.lower().split())
        scored = [
            Hit(
                source_id=d,
                source_version="v1",
                text=t,
                score=float(len(terms & set(t.lower().split()))),
            )
            for d, t in self.docs.items()
            if d not in req.exclude_sources
        ]
        scored = [h for h in scored if h.score > 0]
        scored.sort(key=lambda h: (-h.score, h.source_id))
        return scored[: req.top_k]


class ShortFirst(Engine):
    """Same documents, different ranking: shorter matching documents first."""

    async def __call__(self, req: SearchRequest) -> Sequence[Hit]:
        hits = await super().__call__(req)
        return [h.model_copy(update={"score": 1.0 / len(h.text)}) for h in hits]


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


def _run(inc: IncrementalSearch, queries: list[str], **kw: Any) -> SearchResult:
    return asyncio.run(inc.search(queries, principal="alice", scope=SCOPE, top_k=2, **kw))


def _ids(r: SearchResult) -> list[tuple[str, int]]:
    return [(e.source_id, e.span.start) for e in r.evidence]


def _fresh(
    engine: Engine, policy: AccessPolicy, queries: list[str], version: str = "1"
) -> SearchResult:
    r = ExternalRetriever("docs", engine, data_version=version)
    return _run(IncrementalSearch([r], policy), queries)


Q_AWS, Q_AZ, Q_GCP = "AWS disaster recovery", "Azure disaster recovery", "GCP disaster recovery"


def test_revision_reuses_unchanged_queries_and_matches_a_fresh_run() -> None:
    engine, policy = Engine(), _policy()
    inc = IncrementalSearch([ExternalRetriever("docs", engine, data_version="1")], policy)
    r1 = _run(inc, [Q_AWS, Q_AZ])
    assert (r1.searches_run, r1.searches_reused) == (2, 0)
    r2 = _run(inc, [Q_AWS, Q_GCP])
    assert (r2.searches_run, r2.searches_reused) == (1, 1)
    assert engine.calls == [Q_AWS, Q_AZ, Q_GCP]
    assert _ids(r2) == _ids(_fresh(Engine(), policy, [Q_AWS, Q_GCP]))
    assert r2.text(r2.evidence[0]) == DOCS[r2.evidence[0].source_id]
    assert _run(inc, [Q_AWS, Q_GCP]).searches_run == 0


def test_revocation_without_domain_reruns_every_step() -> None:
    engine, policy = Engine(), _policy()
    inc = IncrementalSearch([ExternalRetriever("docs", engine, data_version="1")], policy)
    _run(inc, [Q_AWS, Q_GCP])
    policy.revoke_source(SCOPE, "aws-dr")
    r = _run(inc, [Q_AWS, Q_GCP])
    assert r.searches_run == 2  # black box: any revocation might matter
    assert "aws-dr" not in {e.source_id for e in r.evidence}
    assert _ids(r) == _ids(_fresh(Engine(), policy, [Q_AWS, Q_GCP]))


def _overlap_domain(query: str, scope: str) -> frozenset[str]:
    """Every document this engine could return for `query`: those sharing a word with it."""
    terms = set(query.lower().split())
    return frozenset(d for d, t in DOCS.items() if terms & set(t.lower().split()))


def test_revocation_with_domain_reruns_only_affected_steps() -> None:
    engine, policy = Engine(), _policy()
    r = ExternalRetriever("docs", engine, data_version="1", domain=_overlap_domain)
    inc = IncrementalSearch([r], policy)
    _run(inc, [Q_AWS, Q_GCP])
    policy.revoke_source(SCOPE, "aws-cost")  # shares no word with the GCP query
    res = _run(inc, [Q_AWS, Q_GCP])
    assert (res.searches_run, res.searches_reused) == (1, 1)
    assert _ids(res) == _ids(_fresh(Engine(), policy, [Q_AWS, Q_GCP]))
    policy.restore_source(SCOPE, "aws-cost")
    assert _run(inc, [Q_AWS, Q_GCP]).searches_run == 0  # the earlier result is valid again


def test_a_domain_that_misses_sources_fails_loudly_not_stale() -> None:
    """A wrong `domain` keeps the old signature; the validator refuses the cached result
    (it cites the revoked source), and the rerun's different content under that signature
    stops the run instead of being served."""
    engine, policy = Engine(), _policy()

    def too_narrow(query: str, scope: str) -> frozenset[str]:
        return frozenset(d for d in DOCS if d.startswith(query.split()[0].lower()))

    inc = IncrementalSearch(
        [ExternalRetriever("docs", engine, data_version="1", domain=too_narrow)], policy
    )
    first = _run(inc, [Q_GCP])
    assert "aws-dr" in {e.source_id for e in first.evidence}  # GCP query also finds AWS text
    policy.revoke_source(SCOPE, "aws-dr")
    with pytest.raises(BaseException) as info:
        _run(inc, [Q_GCP])
    assert _contains(info.value, DeterminismViolation)


def test_data_version_bump_reruns_everything() -> None:
    engine, policy = Engine(), _policy()
    r = ExternalRetriever("docs", engine, data_version="1")
    inc = IncrementalSearch([r], policy)
    _run(inc, [Q_AWS, Q_GCP])
    engine.docs["gcp-dr"] = "GCP disaster recovery now with dual region buckets"
    r.data_version = "2"
    res = _run(inc, [Q_AWS, Q_GCP])
    assert res.searches_run == 2
    assert {e.source_id: e.span.end for e in res.evidence}["gcp-dr"] == len(engine.docs["gcp-dr"])


def test_two_retrievers_are_fused_per_query() -> None:
    policy = _policy()
    a, b = Engine(), ShortFirst()  # same passages (fusion requires one span format)
    inc = IncrementalSearch(
        [
            ExternalRetriever("kw", a, data_version="1"),
            ExternalRetriever("kw2", b, data_version="1"),
        ],
        policy,
    )
    r1 = _run(inc, [Q_AWS, Q_AZ])
    assert r1.searches_run == 4
    r2 = _run(inc, [Q_AWS, Q_GCP])
    assert (r2.searches_run, r2.searches_reused) == (2, 2)
    assert set(r2.per_query) == {Q_AWS, Q_GCP}


def test_contract_violations_fail_closed() -> None:
    policy = _policy()
    policy.revoke_source(SCOPE, "aws-dr")

    async def leaky(req: SearchRequest) -> Sequence[Hit]:
        return [Hit(source_id="aws-dr", source_version="v1", text="x", score=1.0)]

    async def greedy(req: SearchRequest) -> Sequence[Hit]:
        return [Hit(source_id=f"d{i}", source_version="v1", text="x", score=1.0) for i in range(5)]

    for fn in (leaky, greedy):
        inc = IncrementalSearch([ExternalRetriever("bad", fn, data_version="1")], policy)
        with pytest.raises(BaseException) as info:
            _run(inc, [Q_AWS])
        assert _contains(info.value, RetrieverContractError)


def test_no_access_is_refused_before_any_search() -> None:
    engine = Engine()
    inc = IncrementalSearch([ExternalRetriever("docs", engine, data_version="1")], _policy())
    with pytest.raises(AccessDenied):
        asyncio.run(inc.search([Q_AWS], principal="mallory", scope=SCOPE))
    assert engine.calls == []


def test_configuration_errors() -> None:
    with pytest.raises(ValueError):
        ExternalRetriever("docs", Engine(), data_version="")
    r = ExternalRetriever("docs", Engine(), data_version="1")
    with pytest.raises(ValueError):
        IncrementalSearch([r, r], _policy())
    with pytest.raises(ValueError):
        IncrementalSearch([r], _policy()).plan([], scope=SCOPE, top_k=2)
