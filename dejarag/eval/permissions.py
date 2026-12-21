"""A permission workload: many users share one cache while access changes in both directions.

    uv run python -m dejarag.eval.permissions [--levels 0.1 0.3] [--seeds 0 1 2]

The test sequences form one stream (sequence i belongs to user i mod USERS). Users belong to
groups; a section restricted to a group is hidden from users outside it. Before each turn an
access event may happen: a user joins or leaves a group, or a section is restricted or opened
again. Documents switch to the newer filings halfway through the stream. Every system sees the
same stream and keeps one cache for the whole run; `full` searches fresh every turn and is the
reference each system must reproduce.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dejarag.canonical import hash_canonical
from dejarag.compiler.intent import Intent

USERS, GROUPS, EVENT_P = 20, 6, 0.2
SYSTEMS = (
    "full",
    "dejarag",
    "dq_dense_basis",
    "exact_scope",
    "exact_provenance",
    "exact_postfilter",
    "ssc@0.95",
    "exact_versioned",
)


@dataclass(frozen=True)
class Turn:
    seq: str
    step: int
    kind: str
    intent: dict[str, Any]
    user: int
    snapshot: int
    hidden: frozenset[str]  # sections this user cannot see at this turn
    event: str | None  # the access event applied just before this turn, if any


def build_stream(seqs: Sequence[Any], sections: Sequence[str], r: float, seed: int) -> list[Turn]:
    """The whole stream with each turn's visibility, deterministic in (r, seed)."""
    rng = random.Random(f"perm-stream-{r}-{seed}")
    groups = {u: set(rng.sample(range(GROUPS), rng.choice([1, 2]))) for u in range(USERS)}
    acl: dict[str, int] = {s: rng.randrange(GROUPS) for s in sorted(sections) if rng.random() < r}
    by_company: dict[str, list[str]] = {}
    for s in sorted(sections):
        by_company.setdefault(s.split("-10k-")[0], []).append(s)
    turns: list[Turn] = []
    half = len(seqs) // 2
    for i, q in enumerate(seqs):
        user = i % USERS
        snapshot = 0 if i < half else 1
        for j, st in enumerate(q.steps):
            event = None
            if rng.random() < EVENT_P:
                if rng.random() < 0.5:  # membership change
                    u = rng.randrange(USERS)
                    g = rng.randrange(GROUPS)
                    if g in groups[u] and len(groups[u]) > 1:
                        groups[u].discard(g)
                        event = f"user {u} leaves group {g}"
                    elif g not in groups[u]:
                        groups[u].add(g)
                        event = f"user {u} joins group {g}"
                else:  # a section is restricted or opened again
                    if rng.random() < 0.5:
                        pool = [s for c in st.intent["entities"] for s in by_company.get(c, [])]
                    else:
                        pool = list(sections)
                    pool = sorted(pool)
                    open_ = [s for s in pool if s not in acl]
                    closed = [s for s in pool if s in acl]
                    if open_ and (not closed or rng.random() < 0.5):
                        s = rng.choice(open_)
                        acl[s] = rng.randrange(GROUPS)
                        event = f"{s} restricted to group {acl[s]}"
                    elif closed:
                        s = rng.choice(closed)
                        del acl[s]
                        event = f"{s} opened"
            hidden = frozenset(s for s, g in acl.items() if g not in groups[user])
            turns.append(Turn(q.id, j, st.kind, st.intent, user, snapshot, hidden, event))
    return turns


async def run_level(
    env: Any, world: Any, turns: Sequence[Turn], meta: dict[str, Any], log: Any
) -> None:
    from dejarag.eval.runner import _versions, score_evidence
    from dejarag.eval.systems import WorldState, all_systems, new_policy

    versions = _versions(env)
    chosen = {s.name: s for s in all_systems(env) if s.name in SYSTEMS}
    gold_cache: dict[tuple[int, str, frozenset[str]], Any] = {}
    for name in SYSTEMS:
        system = chosen[name]
        await system.reset()  # once per run: the cache is shared by all users and turns
        for t in turns:
            policy = new_policy(world.scope)
            for s in t.hidden:
                policy.revoke_source(world.scope, s)
            intent = Intent.model_validate(t.intent, context={"domain": world.domain})
            out = await system.turn(intent, WorldState(snapshot=t.snapshot, policy=policy))
            gk = (t.snapshot, json.dumps(t.intent, sort_keys=True), t.hidden)
            if gk not in gold_cache:
                gold_cache[gk] = world.gold_slots(
                    t.snapshot, env.snapshots[t.snapshot].corpus, intent, t.hidden
                )
            row = {
                **meta,
                "system": name,
                "seq": t.seq,
                "step": t.step,
                "kind": t.kind,
                "user": t.user,
                "snapshot": t.snapshot,
                "n_hidden": len(t.hidden),
                "event": t.event,
                "executed_nodes": out.executed_nodes,
                "reused_nodes": out.reused_nodes,
                "retrieval_ops": out.retrieval_ops,
                "seconds": out.seconds,
                "output_key": hash_canonical(
                    "bench-output",
                    [
                        [e.source_id, e.source_version, e.span.start, e.span.end]
                        for e in out.evidence
                    ],
                ),
                **score_evidence(out.evidence, gold_cache[gk], versions[t.snapshot], t.hidden),
            }
            log.write(json.dumps(row) + "\n")
        log.flush()
        print(meta["r"], meta["seed"], name, "done", flush=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=float, nargs="+", default=[0.1, 0.3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("results/deltabench/permissions.jsonl"))
    args = ap.parse_args()

    from dejarag.eval.edgar_bench import BENCH_DIR, NOCONTEXT_ROOT, EdgarWorld
    from dejarag.eval.synth import Sequence as Seq
    from dejarag.eval.systems import Env
    from dejarag.llm.ollama import OllamaEmbedder
    from dejarag.operators.embedding import CachedEmbedder

    world = EdgarWorld(NOCONTEXT_ROOT)
    lines = (BENCH_DIR / "sequences.jsonl").read_text(encoding="utf-8").splitlines()
    seqs = [Seq.model_validate_json(x) for x in lines if x.strip()]
    seqs = [q for q in seqs if q.split == "test"][: args.n]
    inner = await OllamaEmbedder.connect("bge-m3")
    emb = CachedEmbedder(inner, str(Path("data") / "edgar" / "embeddings.sqlite3"))
    env = await Env.create(
        {0: world.corpus(0), 1: world.corpus(1)},
        world.scope,
        "R3",
        domain=world.domain,
        embedder=emb,
    )
    sections = sorted(
        {d.source_id for d in world.corpus(0).documents}
        & {d.source_id for d in world.corpus(1).documents}
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as log:
        for r in args.levels:
            for seed in args.seeds:
                turns = build_stream(seqs, sections, r, seed)
                meta = {"run_id": run_id, "r": r, "seed": seed}
                await run_level(env, world, turns, meta, log)
    print("run", run_id)


if __name__ == "__main__":
    asyncio.run(main())
