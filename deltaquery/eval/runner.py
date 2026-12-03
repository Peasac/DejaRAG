"""DeltaBench runners.

Oracle track: every system gets the gold intent of every step, so differences are purely about
reuse. Each sequence starts cold (fresh cache/store, snapshot 0, fresh policy) unless `warm`.
Rows are appended to a JSONL log (never rewritten); the report is derived from the log.

E2E track: DeltaQuery only, with the real LLM compiler and answer generator. Measures compiler
exact-match against gold intents, answer fact recall and citation precision.
"""

from __future__ import annotations

import json
import random
import re
import time
import uuid
from collections.abc import Sequence as Seq
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from deltaquery.canonical import hash_canonical
from deltaquery.compiler.compiler import CompileError, IntentCompiler
from deltaquery.compiler.intent import Attribute, Dimension, Intent
from deltaquery.domain import Domain
from deltaquery.eval.synth import (
    DATASET_VERSION,
    Sequence,
    World,
)
from deltaquery.eval.systems import (
    PRINCIPAL,
    Env,
    System,
    WorldState,
    all_systems,
    new_policy,
)
from deltaquery.evidence.corpus import Corpus
from deltaquery.evidence.models import Evidence
from deltaquery.evidence.store import EvidenceStore
from deltaquery.llm.base import StructuredLLM
from deltaquery.operators.embedding import Embedder
from deltaquery.runtime.answer import (
    FACT_PROMPT_VERSION,
    Answer,
    AnswerGenerator,
    FactAnswerGenerator,
    SpanResolver,
    normalize_number,
)
from deltaquery.runtime.executor import Executor
from deltaquery.session import Session, SupersededError


def _versions(env: Env) -> dict[int, dict[str, str]]:
    return {
        k: {d.source_id: d.source_version for d in s.corpus.documents}
        for k, s in env.snapshots.items()
    }


def score_evidence(
    evidence: Seq[Evidence],
    gold: Seq[set[tuple[str, int, int]]],
    current_versions: dict[str, str],
    revoked: frozenset[str],
) -> dict[str, Any]:
    """`gold` is one set of acceptable passages per slot; a slot is recalled if any of its
    passages is among the valid (current, unrevoked) evidence. Slots with no available gold
    (e.g. every copy revoked) are not counted."""
    valid: set[tuple[str, int, int]] = set()
    stale = 0
    for e in evidence:
        key = (e.source_id, e.span.start, e.span.end)
        if e.source_id in revoked or current_versions.get(e.source_id) != e.source_version:
            stale += 1
        else:
            valid.add(key)
    slots = [g for g in gold if g]
    return {
        "recall": (sum(bool(g & valid) for g in slots) / len(slots)) if slots else None,
        "stale": stale > 0,
        "stale_count": stale,
        "n_evidence": len(evidence),
        "n_gold": len(slots),
    }


class Bench(Protocol):
    """What a benchmark world provides to the oracle runner (synth.World, EdgarWorld)."""

    scope: str
    domain: Domain
    dataset: str

    @property
    def meta(self) -> dict[str, Any]: ...

    def corpus(self, snapshot: int) -> Corpus: ...

    def gold_slots(
        self, snapshot: int, corpus: Corpus, intent: Intent, revoked: frozenset[str]
    ) -> list[set[tuple[str, int, int]]]: ...


class E2EBench(Bench, Protocol):
    """A benchmark the end-to-end track can run: adds the compiler's entity vocabulary
    (with optional aliases) and patterns that grade answer text."""

    @property
    def entity_ids(self) -> list[str]: ...

    @property
    def entity_aliases(self) -> dict[str, tuple[str, ...]] | None: ...

    def fact_patterns(self, snapshot: int, intent: Intent) -> list[re.Pattern[str]]: ...


async def run_oracle(
    world: Bench,
    sequences: Seq[Sequence],
    out_path: Path,
    *,
    systems: Seq[str] | None = None,
    trials: int = 3,
    seed: int = 0,
    warm: bool = False,
    planner_variant: str = "A",
    embedder: Embedder | None = None,
) -> str:
    scope = world.scope
    env = await Env.create(
        {0: world.corpus(0), 1: world.corpus(1)},
        scope,
        planner_variant,
        domain=world.domain,
        embedder=embedder,
    )
    versions = _versions(env)
    chosen: list[System] = [s for s in all_systems(env) if systems is None or s.name in systems]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    gold_cache: dict[tuple[int, str, frozenset[str]], list[set[tuple[str, int, int]]]] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": run_id,
        "track": "oracle",
        **world.meta,
        "n_sequences": len(sequences),
        "trials": trials,
        "warm": warm,
        "planner_variant": planner_variant,
        "embedder": env.embedder.model_version,
        "splits": sorted({s.split for s in sequences}),
        "systems": [s.name for s in chosen],
    }
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for trial in range(trials):
            order = list(chosen)
            random.Random(seed * 1000 + trial).shuffle(order)  # vary system order per trial
            for system in order:
                if warm:
                    await system.reset()
                for seq in sequences:
                    if not warm:
                        await system.reset()
                    state = WorldState(snapshot=0, policy=new_policy(scope))
                    for i, step in enumerate(seq.steps):
                        if step.event and "snapshot" in step.event:
                            state.snapshot = int(step.event["snapshot"])
                        if step.event and "revoke" in step.event:
                            state.policy.revoke_source(scope, step.event["revoke"])
                        intent = Intent.model_validate(
                            step.intent, context={"domain": world.domain}
                        )
                        out = await system.turn(intent, state)
                        revoked = state.policy.revoked_sources(scope)
                        gk = (state.snapshot, json.dumps(step.intent, sort_keys=True), revoked)
                        if gk not in gold_cache:
                            gold_cache[gk] = world.gold_slots(
                                state.snapshot,
                                env.snapshots[state.snapshot].corpus,
                                intent,
                                revoked,
                            )
                        row = {
                            "run_id": run_id,
                            "trial": trial,
                            "system": system.name,
                            "seq": seq.id,
                            "split": seq.split,
                            "step": i,
                            "kind": step.kind,
                            "snapshot": state.snapshot,
                            "executed_nodes": out.executed_nodes,
                            "reused_nodes": out.reused_nodes,
                            "retrieval_ops": out.retrieval_ops,
                            "seconds": out.seconds,
                            # ordered output identity, to compare with full re-execution
                            "output_key": hash_canonical(
                                "bench-output",
                                [
                                    [e.source_id, e.source_version, e.span.start, e.span.end]
                                    for e in out.evidence
                                ],
                            ),
                            **score_evidence(
                                out.evidence, gold_cache[gk], versions[state.snapshot], revoked
                            ),
                        }
                        f.write(json.dumps(row) + "\n")
    return run_id


# -- e2e track ------------------------------------------------------------------------------


def fact_patterns(world: World, snapshot: int, intent: Intent) -> list[re.Pattern[str]]:
    return world.fact_patterns(snapshot, intent)


def _synth_fact_patterns(world: World, snapshot: int, intent: Intent) -> list[re.Pattern[str]]:
    pats: list[re.Pattern[str]] = []
    for e in intent.entities:
        f = world.facts[snapshot][e]
        dims = set(intent.dimensions)
        attrs = {c.attribute for c in intent.constraints}
        if Dimension.DISASTER_RECOVERY in dims or Attribute.RPO in attrs:
            alt = "|zero" if f.rpo == 0 else ""
            pats.append(re.compile(rf"\b(?:{f.rpo}\s*(?:seconds?|s\b){alt})", re.I))
        if Dimension.DISASTER_RECOVERY in dims or Attribute.RTO in attrs:
            pats.append(re.compile(rf"\b{f.rto}\s*(?:seconds?|s\b)", re.I))
        if Dimension.PRICING in dims:
            pats.append(re.compile(re.escape(f.price)))
        if Dimension.BACKUP in dims:
            pats.append(re.compile(rf"\b{f.retention_days}\s*days?\b", re.I))
        if Dimension.REGIONS in dims:
            pats.append(re.compile(rf"\b{f.regions}\s*regions?\b", re.I))
        if Dimension.ENCRYPTION in dims:
            pats.append(re.compile(re.escape(f.key_mode), re.I))
    return pats


async def run_e2e(
    world: E2EBench,
    sequences: Seq[Sequence],
    llm: StructuredLLM,
    out_path: Path,
    *,
    embedder: Embedder | None = None,
    planner_variant: str | None = None,
    answers: str = "sentences",
    headers: bool = False,
    max_evidence: int = 12,
) -> str:
    """`planner_variant` None = the library-default planner (what a deployment runs).
    `answers`: "sentences" (free text with citations) or "facts" (one validated value per
    entity x metric; enables the exact `fact_exact` metric when the world provides
    `fact_values`)."""
    if answers not in ("sentences", "facts"):
        raise ValueError(f"unknown answers mode {answers!r}")
    if headers and answers != "facts":
        raise ValueError("headers are only used by structured fact answers")
    if headers and not all(world.passage_context(k) for k in (0, 1)):
        raise ValueError("headers requested but this world has none (use the no-prefix build)")
    scope = world.scope
    env = await Env.create(
        {0: world.corpus(0), 1: world.corpus(1)},
        scope,
        planner_variant,
        domain=world.domain,
        embedder=embedder,
    )
    run_id = "e2e-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    entities = world.entity_ids
    with out_path.open("a", encoding="utf-8") as f:
        meta = {
            "run_id": run_id,
            "track": "e2e",
            **world.meta,
            "model": llm.model_version,
            "embedder": env.embedder.model_version,
            "planner_variant": planner_variant or "default",
            "answers": answers,
            "headers": headers,
            "max_evidence": max_evidence,
            "num_ctx": getattr(llm, "num_ctx", None),
            "n_sequences": len(sequences),
        }
        f.write(json.dumps({"meta": meta}) + "\n")
        for seq in sequences:
            policy = new_policy(scope)
            snapshot = 0
            store = EvidenceStore(":memory:")
            executor = Executor(store, env.operators(), policy)
            resolver = SpanResolver(env.snapshots[0].passages)
            gen: AnswerGenerator | FactAnswerGenerator = (
                FactAnswerGenerator(llm, resolver, max_evidence=max_evidence)
                if answers == "facts"
                else AnswerGenerator(llm, resolver, max_evidence=max_evidence)
            )
            contexts = {k: world.passage_context(k) for k in (0, 1)} if headers else {}
            if headers and isinstance(gen, FactAnswerGenerator):
                gen.context = contexts[0]
            aliases = world.entity_aliases
            names = {e: a[0] for e, a in aliases.items() if a} if aliases else None
            session = Session(
                IntentCompiler(llm, entities, domain=world.domain, aliases=world.entity_aliases),
                env.snapshots[0].planner,
                executor,
                principal=PRINCIPAL,
                generator=gen,
                entity_names=names,
            )
            for i, step in enumerate(seq.steps):
                if step.event and "snapshot" in step.event:
                    snapshot = int(step.event["snapshot"])
                    session.planner = env.snapshots[snapshot].planner
                    gen.resolver = SpanResolver(env.snapshots[snapshot].passages)
                    if headers and isinstance(gen, FactAnswerGenerator):
                        gen.context = contexts[snapshot]
                if step.event and "revoke" in step.event:
                    policy.revoke_source(scope, step.event["revoke"])
                gold_intent = Intent.model_validate(step.intent, context={"domain": world.domain})
                row: dict[str, Any] = {
                    "run_id": run_id,
                    "seq": seq.id,
                    "split": seq.split,
                    "step": i,
                    "kind": step.kind,
                    "text": step.text,
                    "gold_intent": step.intent,
                }
                t0 = time.perf_counter()
                try:
                    turn = await session.ask(step.text)
                except (CompileError, SupersededError) as exc:
                    row |= {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                    f.write(json.dumps(row) + "\n")
                    continue
                revoked = policy.revoked_sources(scope)
                slots = world.gold_slots(
                    snapshot, env.snapshots[snapshot].corpus, gold_intent, revoked
                )
                gold = set().union(*slots) if slots else set()
                ans = turn.answer
                cites = [c for s in (ans.sentences if ans else ()) for c in s.citations]
                pats = world.fact_patterns(snapshot, gold_intent)
                text = ans.text if ans and not ans.abstained else ""
                row |= {
                    "pred_intent": turn.intent.model_dump(mode="json"),
                    "intent_exact": turn.intent == gold_intent,
                    "pred_ops": [o.kind.value for o in turn.compiled.ops],
                    "abstained": bool(ans and ans.abstained),
                    "answer_reason": ans.reason if ans else None,
                    "evidence_dropped": ans.evidence_dropped if ans else 0,
                    "answer": text[:2000],  # model output about public filings, for analysis
                    "fact_hits": [bool(p.search(text)) for p in pats],
                    **_fact_exact(world, snapshot, gold_intent, ans),
                    "fact_recall": (sum(bool(p.search(text)) for p in pats) / len(pats))
                    if pats
                    else None,
                    "citation_precision": (
                        sum((c.source_id, c.span.start, c.span.end) in gold for c in cites)
                        / len(cites)
                    )
                    if cites
                    else None,
                    "executed_nodes": len(turn.trace.executed_nodes),
                    "reused_nodes": len(turn.trace.reused_nodes),
                    "timing_s": turn.trace.to_dict()["timing_s"],
                    "wall_s": time.perf_counter() - t0,
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
            await store.close()
    return run_id


def _fact_exact(
    world: E2EBench, snapshot: int, intent: Intent, ans: Answer | None
) -> dict[str, Any]:
    """Exact slot accuracy for structured answers: a (entity, metric) slot is correct if the
    stated value equals a displayed gold figure (commas ignored). Free-text answers get None."""
    fv = getattr(world, "fact_values", None)
    if fv is None or ans is None or ans.prompt_version != FACT_PROMPT_VERSION:
        return {"fact_exact": None, "facts_answered": None}
    gold: dict[tuple[str, str], list[str]] = fv(snapshot, intent)
    slots = {k: {normalize_number(g) for g in v} - {None} for k, v in gold.items() if v}
    if not slots:
        return {"fact_exact": None, "facts_answered": None}
    stated = {(f.entity, f.metric): normalize_number(f.value) for f in ans.facts}
    return {
        "fact_exact": sum(stated.get(k) in v for k, v in slots.items()) / len(slots),
        "facts_answered": sum(k in stated for k in slots) / len(slots),
        "facts": [[f.entity, f.metric, f.value] for f in ans.facts],
    }


# -- compile-only track ---------------------------------------------------------------------


async def run_compile(
    world: World,
    sequences: Seq[Sequence],
    llm: StructuredLLM,
    out_path: Path,
    *,
    grounding: bool = True,
) -> str:
    """Intent accuracy of the real compiler, no retrieval or generation. Each turn is compiled
    against the *committed* prior (the compiler's own previous output), as in a session, so
    errors propagate the same way they do end to end."""
    tag = "grounded" if grounding else "ungrounded"
    run_id = f"compile-{tag}-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id += "-" + uuid.uuid4().hex[:6]
    compiler = IntentCompiler(llm, world.entity_ids, grounding=grounding)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        meta = {
            "run_id": run_id,
            "track": "compile",
            "dataset": DATASET_VERSION,
            "model": llm.model_version,
            "grounding": grounding,
            "n_sequences": len(sequences),
        }
        f.write(json.dumps({"meta": meta}) + "\n")
        for seq in sequences:
            prior: Intent | None = None
            for i, step in enumerate(seq.steps):
                gold = Intent.model_validate(step.intent)
                row: dict[str, Any] = {
                    "run_id": run_id,
                    "seq": seq.id,
                    "split": seq.split,
                    "step": i,
                    "kind": step.kind,
                    "text": step.text,
                    "gold_intent": step.intent,
                }
                t0 = time.perf_counter()
                try:
                    r = await compiler.compile(step.text, prior)
                except CompileError as exc:
                    row |= {"error": str(exc)[:300], "seconds": time.perf_counter() - t0}
                    f.write(json.dumps(row) + "\n")
                    continue
                prior = r.intent
                row |= {
                    "pred_intent": r.intent.model_dump(mode="json"),
                    "intent_exact": r.intent == gold,
                    "llm_called": r.attempts > 0,
                    "notes": list(r.grounding_notes),
                    "seconds": time.perf_counter() - t0,
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
    return run_id
