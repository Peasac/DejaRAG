"""Hit rules of the permission-aware cache baselines."""

from __future__ import annotations

from test_fact_answers import _setup

from deltaquery.eval.systems import CacheEntry, CacheKeyConfig, accept_hit

NONE: frozenset[str] = frozenset()


def _entry(hidden: frozenset[str] = NONE) -> CacheEntry:
    _, ev = _setup()
    return CacheEntry(tuple(ev), hidden)


def test_plain_exact_cache_serves_revoked_evidence() -> None:
    e = _entry()
    assert accept_hit(e, CacheKeyConfig(), frozenset({"acme-10k-item8"})) == e.evidence


def test_postfilter_drops_only_revoked_evidence() -> None:
    e = _entry()
    out = accept_hit(e, CacheKeyConfig(on_hit="postfilter"), frozenset({"acme-10k-item8"}))
    assert out is not None and {x.source_id for x in out} == {"zeta-10k-item8"}


def test_provenance_rejects_revoked_and_restored_and_keeps_unrelated() -> None:
    cfg = CacheKeyConfig(on_hit="provenance")
    e = _entry()
    assert accept_hit(e, cfg, frozenset({"acme-10k-item8"})) is None
    assert accept_hit(e, cfg, frozenset({"other"})) == e.evidence
    # computed while "other" was hidden; "other" is readable again, so it might now rank
    assert accept_hit(_entry(frozenset({"other"})), cfg, NONE) is None
    assert accept_hit(_entry(frozenset({"other"})), cfg, frozenset({"other"})) is not None
