"""Phase 24: sharing search steps across users with different permissions (project.md).

    uv run python -m deltaquery.eval.sharing [--levels 0.1 0.3 0.5] [--seeds 0 1 2] [--n 100]

Every system runs the same plans. A user's hidden sources are excluded at retrieval, so a fresh
run (`full`) is what that user may see; every other system must reproduce it exactly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deltaquery.canonical import hash_canonical
from deltaquery.compiler.intent import Intent
from deltaquery.evidence.models import Evidence
from deltaquery.operators.base import ExecutionContext, Operator
from deltaquery.runtime.models import Node, Plan

SYSTEMS = ("full", "per_user", "same_vis", "cert")
RETRIEVERS = frozenset({"bm25", "dense"})
N_USERS, N_GROUPS = 20, 4


def permissions(sources: Sequence[str], r: float, seed: int) -> dict[int, frozenset[str]]:
    """user -> hidden sources. Restricted with probability r, then visible to one group."""
    rng = random.Random(f"perm-{r}-{seed}")
    owner = {s: rng.randrange(N_GROUPS) for s in sorted(sources) if rng.random() < r}
    return {u: frozenset(s for s, g in owner.items() if g != u % N_GROUPS) for u in range(N_USERS)}


def content_key(ev: Sequence[Evidence]) -> str:
    """Identity of a result: passages, order and scores (not run-specific metadata)."""
    return hash_canonical(
        "content",
        [[e.source_id, e.source_version, e.span.start, e.span.end, e.score] for e in ev],
    )


@dataclass
class CertEntry:
    ranked: tuple[Evidence, ...]  # top-K' over the step's whole domain
    exhaustive: bool  # fewer than K' candidates existed: the list is the whole domain


@dataclass
class Stats:
    ops: int = 0
    cert_builds: int = 0
    cert_hits: int = 0
    cert_short: int = 0  # certificate existed but too few visible items remained


@dataclass
class Shared:
    steps: dict[str, tuple[Evidence, ...]] = field(default_factory=dict)
    certs: dict[str, CertEntry] = field(default_factory=dict)


async def run_plan(
    plan: Plan,
    registry: dict[tuple[Any, ...], Operator[Any]],
    system: str,
    user: int,
    hidden: frozenset[str],
    cache: Shared,
    stats: Stats,
) -> tuple[Evidence, ...]:
    now = datetime.now(UTC)
    done: dict[str, tuple[Evidence, ...]] = {}

    async def execute(
        op: Operator[Any],
        params: Any,
        inputs: list[tuple[Evidence, ...]],
        key: str,
        excl: frozenset[str],
    ) -> tuple[Evidence, ...]:
        from deltaquery.evidence.models import Artifact

        arts = [
            Artifact.model_construct(evidence=ev, output_contract="ranked_passages")
            for ev in inputs
        ]
        ctx = ExecutionContext(
            signature=key, access_scope=plan.nodes[0].access_scope, now=now, excluded_sources=excl
        )
        return tuple(await op.run(params, arts, ctx))

    async def resolve(node: Node) -> tuple[Evidence, ...] | None:
        op = registry[(node.operator, node.source_snapshot, node.index_version, node.model_version)]
        inputs = [done[i] for i in node.input_ids]
        if node.skip_if_nonempty is not None and done[node.skip_if_nonempty]:
            return None
        params = op.parse_params(node.canonical_parameters)
        is_ret = node.operator in RETRIEVERS
        if system == "full":
            stats.ops += is_ret
            return await execute(op, params, inputs, "full", hidden)
        parts: dict[str, Any] = {
            "op": node.operator,
            "params": node.canonical_parameters,
            "inputs": [content_key(x) for x in inputs],
            "versions": [node.source_snapshot, node.index_version, node.model_version],
        }
        if system == "per_user":
            parts["user"] = user
        else:  # same_vis and cert: the hidden sources this step's result can depend on
            parts["hidden"] = sorted(op.access_dependencies(params, node.access_scope, hidden))
        key = hash_canonical("share-step", parts)
        hit = cache.steps.get(key)
        if hit is not None:
            return hit
        ev: tuple[Evidence, ...] | None = None
        if system == "cert" and node.operator == "dense":
            ev = await certified(op, params, node, key)
        if ev is None:
            stats.ops += is_ret
            ev = await execute(op, params, inputs, key, hidden)
        cache.steps[key] = ev
        return ev

    async def certified(
        op: Operator[Any], params: Any, node: Node, key: str
    ) -> tuple[Evidence, ...] | None:
        k = params.top_k
        wide = op.parse_params({**node.canonical_parameters, "top_k": min(100, 2 * k)})
        ckey = hash_canonical(
            "share-cert",
            {
                "params": wide.model_dump(mode="json"),
                "versions": [node.source_snapshot, node.index_version, node.model_version],
            },
        )
        entry = cache.certs.get(ckey)
        if entry is None:
            stats.ops += 1
            stats.cert_builds += 1
            ranked = await execute(op, wide, [], ckey, frozenset())
            entry = CertEntry(ranked, len(ranked) < wide.top_k)
            cache.certs[ckey] = entry
        visible = [e for e in entry.ranked if e.source_id not in hidden]
        if len(visible) >= k or entry.exhaustive:
            stats.cert_hits += 1
            return tuple(e.model_copy(update={"retrieval_node_id": key}) for e in visible[:k])
        stats.cert_short += 1
        return None

    for layer in plan.layers():
        for node in layer:
            out = await resolve(node)
            done[node.id] = () if out is None else out
    return done[plan.output_id]


async def run_level(
    env: Any, world: Any, seqs: Sequence[Any], r: float, seed: int
) -> dict[str, Any]:
    from deltaquery.eval.systems import _registry

    registry = _registry(env.operators())
    sources = {d.source_id for k in env.snapshots for d in env.snapshots[k].corpus.documents}
    hidden = permissions(sorted(sources), r, seed)
    out: dict[str, Any] = {"r": r, "seed": seed}
    reference: dict[tuple[str, int], str] = {}
    for system in SYSTEMS:
        cache, stats = Shared(), Stats()
        exact = turns = 0
        t0 = time.perf_counter()
        for i, seq in enumerate(seqs):
            user = i % N_USERS
            snapshot = 0
            for j, step in enumerate(seq.steps):
                if step.event and "snapshot" in step.event:
                    snapshot = int(step.event["snapshot"])
                intent = Intent.model_validate(step.intent, context={"domain": world.domain})
                plan = env.snapshots[snapshot].planner.build(intent)
                ev = await run_plan(plan, registry, system, user, hidden[user], cache, stats)
                key = content_key(ev)
                if system == "full":
                    reference[(seq.id, j)] = key
                exact += key == reference[(seq.id, j)]
                turns += 1
        out[system] = {
            "ops": stats.ops,
            "ops_per_turn": stats.ops / turns,
            "exact": exact,
            "turns": turns,
            "cert_builds": stats.cert_builds,
            "cert_hits": stats.cert_hits,
            "cert_short": stats.cert_short,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(r, seed, system, json.dumps(out[system]), flush=True)
    out["hidden_mean"] = sum(len(h) for h in hidden.values()) / N_USERS
    out["sources"] = len(sources)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("results/deltabench/sharing.jsonl"))
    args = ap.parse_args()

    from deltaquery.eval.edgar_bench import BENCH_DIR, NOCONTEXT_ROOT, EdgarWorld
    from deltaquery.eval.synth import Sequence as Seq
    from deltaquery.eval.systems import Env
    from deltaquery.llm.ollama import OllamaEmbedder
    from deltaquery.operators.embedding import CachedEmbedder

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
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with args.out.open("a", encoding="utf-8") as f:
        for r in args.levels:
            for seed in args.seeds:
                res = await run_level(env, world, seqs, r, seed)
                f.write(json.dumps({"run_id": run_id, "n_seqs": len(seqs), **res}) + "\n")
                f.flush()
    print("run", run_id)


if __name__ == "__main__":
    asyncio.run(main())
