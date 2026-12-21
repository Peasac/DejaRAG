"""The permission workload's event stream (dejarag/eval/permissions.py): deterministic in
(r, seed), visibility follows group membership, and both access directions occur."""

from __future__ import annotations

from dejarag.eval.permissions import GROUPS, USERS, build_stream
from dejarag.eval.synth import Sequence, Step

SECTIONS = [f"{c}-10k-item{i}" for c in ("aapl", "msft", "ko") for i in range(1, 9)]


def _seqs(n: int = 40) -> list[Sequence]:
    intent = {"task": "compare", "entities": ["aapl", "msft"], "dimensions": ["revenue"]}
    return [
        Sequence(
            id=f"test-{i:04d}",
            split="test",
            steps=tuple(Step(kind="new", text="q", intent=intent) for _ in range(5)),
        )
        for i in range(n)
    ]


def test_stream_is_deterministic_and_seed_dependent() -> None:
    a = build_stream(_seqs(), SECTIONS, 0.3, 0)
    assert a == build_stream(_seqs(), SECTIONS, 0.3, 0)
    assert a != build_stream(_seqs(), SECTIONS, 0.3, 1)


def test_stream_shape() -> None:
    turns = build_stream(_seqs(), SECTIONS, 0.3, 0)
    assert len(turns) == 200
    assert {t.user for t in turns} == set(range(USERS))
    assert [t.snapshot for t in turns[:100]] == [0] * 100 and {t.snapshot for t in turns[100:]} == {
        1
    }
    assert all(t.hidden <= set(SECTIONS) for t in turns)
    events = [t.event for t in turns if t.event]
    assert any("restricted" in e for e in events) and any("opened" in e for e in events)
    assert any("joins" in e or "leaves" in e for e in events)
    assert 0 < len(events) < len(turns)
    assert GROUPS == 6


def test_no_restrictions_means_nothing_hidden_until_an_event() -> None:
    turns = build_stream(_seqs(), SECTIONS, 0.0, 0)
    first_restriction = next(i for i, t in enumerate(turns) if t.event and "restricted" in t.event)
    assert all(not t.hidden for t in turns[:first_restriction])
