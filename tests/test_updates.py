"""Document updates without rerunning every search (`ExternalRetriever.apply_update`).

The claim (Executor._previous_version_result): for an engine with independent scores, a result
from an earlier data version that contains none of the changed sources is brought up to date
exactly by a search over only the changed sources. Checked by a randomized differential test
against fresh searches (adds, edits, deletes, revocations, restorations), field for field."""

from __future__ import annotations

import random
from collections.abc import Sequence

import pytest

from dejarag import AccessPolicy, ExternalRetriever, Hit, IncrementalSearch, SearchRequest
from dejarag.operators.external import RetrieverContractError

SCOPE = "docs"


class MutableEngine:
    """Exact dot-product search over documents that can be added, edited and deleted."""

    def __init__(self, seed: int, n_docs: int = 20, n_queries: int = 6, dim: int = 4) -> None:
        self.rng = random.Random(seed)
        self.dim = dim
        self.docs: dict[str, tuple[int, list[float]]] = {}
        for i in range(n_docs):
            self.docs[f"d{i:02d}"] = (1, self._vec())
        self.queries = {f"q{j}": self._vec() for j in range(n_queries)}
        self.calls = 0
        self.full_calls = 0

    def _vec(self) -> list[float]:
        return [self.rng.gauss(0, 1) for _ in range(self.dim)]

    def copy(self) -> MutableEngine:
        other = MutableEngine.__new__(MutableEngine)
        other.rng, other.dim = random.Random(0), self.dim
        other.docs = {d: (v, list(x)) for d, (v, x) in self.docs.items()}
        other.queries = self.queries
        other.calls = other.full_calls = 0
        return other

    def __call__(self, req: SearchRequest) -> Sequence[Hit]:
        self.calls += 1
        self.full_calls += req.only_sources is None
        q = self.queries[req.query]
        hits = [
            Hit(
                source_id=d,
                source_version=f"v{ver}",
                text=f"text of {d} v{ver}",
                score=round(sum(a * b for a, b in zip(q, x, strict=True)), 9),
            )
            for d, (ver, x) in self.docs.items()
            if d not in req.exclude_sources and (req.only_sources is None or d in req.only_sources)
        ]
        hits.sort(key=lambda h: (-h.score, h.source_id))
        return hits[: req.top_k]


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
        tuple((e.source_version, e.score) for e in ev),
    )


@pytest.mark.parametrize("seed", range(16))
def test_randomized_updates_match_fresh_search_exactly(seed: int) -> None:
    rng = random.Random(5000 + seed)
    engine = MutableEngine(seed)
    policy = _policy(set())
    retriever = ExternalRetriever("v", engine, data_version="0", scores_independent=True)
    inc = IncrementalSearch([retriever], policy)
    revoked: set[str] = set()
    version = 0
    for _ in range(30):
        event = rng.random()
        if event < 0.45:  # a document update: add, edit or delete one or two sources
            changed = set()
            for _ in range(rng.randint(1, 2)):
                kind = rng.random()
                if kind < 0.35:
                    d = f"n{version:02d}{len(changed)}"
                    engine.docs[d] = (1, engine._vec())
                elif kind < 0.75 and engine.docs:
                    d = rng.choice(sorted(engine.docs))
                    engine.docs[d] = (engine.docs[d][0] + 1, engine._vec())
                elif len(engine.docs) > 3:
                    d = rng.choice(sorted(engine.docs))
                    del engine.docs[d]
                else:
                    continue
                changed.add(d)
            version += 1
            retriever.apply_update(str(version), changed)
        elif event < 0.6:
            visible = sorted(set(engine.docs) - revoked)
            if visible:
                s = rng.choice(visible)
                revoked.add(s)
                policy.revoke_source(SCOPE, s)
        elif event < 0.7 and revoked:
            s = rng.choice(sorted(revoked))
            revoked.discard(s)
            policy.restore_source(SCOPE, s)
        queries = rng.sample(sorted(engine.queries), rng.randint(1, 4))
        top_k = rng.choice([1, 3, 5])
        got = inc.search_sync(queries, principal="alice", scope=SCOPE, top_k=top_k)
        fresh = IncrementalSearch(
            [
                ExternalRetriever(
                    "v", engine.copy(), data_version=str(version), scores_independent=True
                )
            ],
            _policy(revoked),
        ).search_sync(queries, principal="alice", scope=SCOPE, top_k=top_k)
        assert _snapshot(got) == _snapshot(fresh)
        assert not {e.source_id for e in got.evidence} & revoked


def _setup() -> tuple[MutableEngine, ExternalRetriever, IncrementalSearch]:
    engine = MutableEngine(1)
    engine.docs = {"a": (1, [1.0, 0.0]), "b": (1, [0.8, 0.2]), "c": (1, [0.0, 1.0])}
    engine.dim = 2
    engine.queries = {"x": [1.0, 0.0], "y": [0.0, 1.0]}
    retriever = ExternalRetriever("v", engine, data_version="1", scores_independent=True)
    return engine, retriever, IncrementalSearch([retriever], _policy(set()))


def test_adding_a_document_patches_instead_of_rerunning() -> None:
    engine, retriever, inc = _setup()
    inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=2)
    engine.docs["z"] = (1, [0.9, 0.0])
    retriever.apply_update("2", {"z"})
    r = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=2)
    assert (r.searches_run, r.searches_patched, r.searches_reused) == (0, 2, 0)
    assert [e.source_id for e in r.per_query["x"]] == ["a", "z"]
    assert engine.full_calls == 2  # only the first turn searched everything


def test_editing_a_document_in_a_result_reruns_that_search() -> None:
    engine, retriever, inc = _setup()
    inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)  # x->a, y->c
    engine.docs["a"] = (2, [0.1, 0.1])
    retriever.apply_update("2", {"a"})
    r = inc.search_sync(["x", "y"], principal="alice", scope=SCOPE, top_k=1)
    assert (r.searches_run, r.searches_patched) == (1, 1)
    assert r.per_query["x"][0].source_id == "b"


def test_setting_data_version_directly_still_reruns_everything() -> None:
    _, retriever, inc = _setup()
    inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    retriever.apply_update("2", {"c"})
    retriever.data_version = "3"  # no change list: nothing may be patched
    r = inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    assert (r.searches_run, r.searches_patched) == (1, 0)
    retriever.apply_update("4", {"b"})  # history restarts from version 3
    r = inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    assert (r.searches_run, r.searches_patched) == (0, 1)


def test_without_scores_independent_updates_rerun_everything() -> None:
    engine, _, _ = _setup()
    retriever = ExternalRetriever("v", engine, data_version="1")
    inc = IncrementalSearch([retriever], _policy(set()))
    inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    retriever.apply_update("2", {"c"})
    r = inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    assert (r.searches_run, r.searches_patched) == (1, 0)


def test_engine_ignoring_only_sources_is_refused() -> None:
    engine, retriever, inc = _setup()
    inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)

    def ignores_restriction(req: SearchRequest) -> Sequence[Hit]:
        return engine(SearchRequest(req.query, req.top_k, req.access_scope, req.exclude_sources))

    retriever.search = ignores_restriction  # type: ignore[assignment]
    retriever._is_async = False  # type: ignore[attr-defined]
    retriever.apply_update("2", {"c"})
    with pytest.raises(ExceptionGroup) as info:
        inc.search_sync(["x"], principal="alice", scope=SCOPE, top_k=1)
    assert info.group_contains(RetrieverContractError, match="only_sources")


def test_apply_update_validates_its_arguments() -> None:
    _, retriever, _ = _setup()
    with pytest.raises(ValueError):
        retriever.apply_update("1", {"a"})  # same version
    with pytest.raises(ValueError):
        retriever.apply_update("2", {""})
