"""Systems compared on DeltaBench (oracle-intent track).

All systems except `semantic` and `conv_hybrid` run the *same* plans from the same planner over
the same operators, so differences come only from what they reuse.

- dejarag       the runtime (signatures + validator + access policy), one store per run
- full             same planner, everything re-executed every turn
- exact_naive      per-operator cache keyed on (operator, params, input content); unaware of
                   snapshot/index/model versions and of the access policy
- exact_versioned  exact_naive + snapshot/index/model versions in the key (a competent exact
                   operator cache). Unaware of the access policy. The decisive baseline.
- exact_scope      exact_versioned + the scope's whole policy version in the key (any permission
                   change empties the cache for that scope)
- exact_postfilter exact_versioned, with revoked sources removed from each hit (results can be
                   left shorter than top_k)
- exact_provenance exact_versioned, with a hit accepted only if none of its own evidence is
                   revoked now and nothing hidden when it was computed is readable again. Output
                   exact only if a passage's score does not depend on the other passages; BM25
                   with candidate statistics (Phase 23) does.
- semantic         answer-level cache: if the rendered question's embedding is within a cosine
                   threshold of a cached question, return that turn's evidence; else run fully
- conv_hybrid      one rewritten query per turn (bm25 + dense over everything, rrf); no
                   planner, no cache
Ablations of dejarag (same cache machinery as the exact baselines, keys toggled):
- abl_no_deps      key without input content (no dependency propagation)
- abl_no_versions  = exact_naive + policy version (versions dropped)
- abl_no_policy    = exact_versioned (policy dropped); listed for the ablation table
- dq_coarse_policy dejarag with whole-scope policy versions in signatures (pre-lever-1)
- dq_no_memcache   dejarag without the in-process artifact cache (pre-lever-2)
- dq_no_sufficiency dejarag with the always-retrieve planner (no claim checks)
All other planner-based systems use the sufficiency planner, so they share its savings.

Every cache-based system executes fresh work under the *current* policy (revoked sources are
excluded at retrieval). Stale results can therefore only come from reuse.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from dejarag.canonical import hash_canonical
from dejarag.compiler.intent import Intent, render_question
from dejarag.compiler.planner import PLANNER_VARIANTS, Planner, PlannerConfig
from dejarag.domain import DEFAULT_DOMAIN, Domain
from dejarag.evidence.access import AccessPolicy
from dejarag.evidence.corpus import Corpus, PassageSet
from dejarag.evidence.models import Artifact, Evidence, compute_artifact_hash
from dejarag.evidence.store import EvidenceStore
from dejarag.operators.base import ExecutionContext, Operator
from dejarag.operators.bm25 import BM25Index, BM25Operator, BM25Params
from dejarag.operators.coverage import ClaimCheckOperator
from dejarag.operators.dense import DenseIndex, DenseOperator, DenseParams
from dejarag.operators.embedding import Embedder, HashingEmbedder, l2_normalize
from dejarag.operators.fusion import RRFOperator, RRFParams
from dejarag.operators.merge import MergeOperator
from dejarag.operators.rerank import LabelRerankOperator
from dejarag.runtime.executor import Executor, NodeStatus
from dejarag.runtime.models import Node, Plan

PRINCIPAL = "bench"
RETRIEVERS = frozenset({"bm25", "dense"})


@dataclass
class Snapshot:
    corpus: Corpus
    passages: PassageSet
    bm25: BM25Index
    dense: DenseIndex
    planner: Planner  # with evidence sufficiency (default)
    planner_always: Planner  # always runs targeted retrieval for constraints


@dataclass
class Env:
    """Indexes and planners for every snapshot, shared by all systems (read-only)."""

    snapshots: dict[int, Snapshot]
    scope: str
    embedder: Embedder = field(default_factory=HashingEmbedder)
    domain: Domain = DEFAULT_DOMAIN

    @classmethod
    async def create(
        cls,
        corpora: dict[int, Corpus],
        scope: str,
        planner_variant: str | None = "A",
        domain: Domain = DEFAULT_DOMAIN,
        embedder: Embedder | None = None,
    ) -> Env:
        """`planner_variant` None = library-default PlannerConfig."""
        variant = {} if planner_variant is None else PLANNER_VARIANTS[planner_variant]
        overrides: dict[str, Any] = dict(variant, domain=domain)
        if domain is not DEFAULT_DOMAIN:
            overrides.pop("dimension_queries", None)  # variant B/D queries are cloud-only
        snaps: dict[int, Snapshot] = {}
        embedder = embedder or HashingEmbedder()
        for k, corpus in corpora.items():
            ps = PassageSet(corpus)
            bm25 = BM25Index(ps)
            dense = await DenseIndex.build(ps, embedder, timeout_s=600)
            planner = Planner(
                PlannerConfig(bm25=bm25, dense=dense, access_scope=scope, **overrides)
            )
            always = Planner(
                PlannerConfig(
                    bm25=bm25, dense=dense, access_scope=scope, sufficiency=False, **overrides
                )
            )
            snaps[k] = Snapshot(corpus, ps, bm25, dense, planner, always)
        return cls(snaps, scope, embedder, domain)

    def operators(self, *, dense_basis: bool = False) -> list[Operator[Any]]:
        ops: list[Operator[Any]] = [RRFOperator(), MergeOperator()]
        for s in self.snapshots.values():
            ops += [
                BM25Operator(s.bm25),
                DenseOperator(s.dense, revocation_reuse=dense_basis),
                ClaimCheckOperator(s.passages, self.domain),
                LabelRerankOperator(s.passages, self.domain),
            ]
        return ops


@dataclass
class WorldState:
    snapshot: int
    policy: AccessPolicy


@dataclass(frozen=True)
class TurnOutcome:
    evidence: tuple[Evidence, ...]
    executed_nodes: int
    reused_nodes: int
    retrieval_ops: int  # executed bm25/dense nodes
    seconds: float


class System(Protocol):
    name: str

    async def reset(self) -> None: ...

    async def turn(self, intent: Intent, state: WorldState) -> TurnOutcome: ...


def new_policy(scope: str) -> AccessPolicy:
    p = AccessPolicy()
    p.grant(PRINCIPAL, scope)
    return p


# -- dejarag and full re-execution ------------------------------------------------------


class DejaRAGSystem:
    def __init__(
        self,
        env: Env,
        *,
        reuse: bool = True,
        name: str = "dejarag",
        precise_access: bool = True,
        cache_size: int = 4096,
        sufficiency: bool = True,
        dense_basis: bool = False,
    ) -> None:
        self.env = env
        self.dense_basis = dense_basis
        self.reuse = reuse
        self.name = name
        self.precise_access = precise_access
        self.cache_size = cache_size
        self.sufficiency = sufficiency
        self._store: EvidenceStore | None = None

    async def reset(self) -> None:
        if self._store is not None:
            await self._store.close()
        self._store = EvidenceStore(":memory:", cache_size=self.cache_size)

    async def turn(self, intent: Intent, state: WorldState) -> TurnOutcome:
        assert self._store is not None
        snap = self.env.snapshots[state.snapshot]
        plan = (snap.planner if self.sufficiency else snap.planner_always).build(intent)
        ex = Executor(
            self._store,
            self.env.operators(dense_basis=self.dense_basis),
            state.policy,
            precise_access=self.precise_access,
        )
        t0 = time.perf_counter()
        r = await ex.execute(plan, principal=PRINCIPAL, reuse=self.reuse)
        dt = time.perf_counter() - t0
        executed = [t for t in r.trace if t.status is NodeStatus.EXECUTED]
        return TurnOutcome(
            evidence=r.output.evidence,
            executed_nodes=len(executed),
            reused_nodes=sum(t.status is NodeStatus.REUSED for t in r.trace),
            retrieval_ops=sum(t.operator in RETRIEVERS for t in executed),
            seconds=dt,
        )


# -- generic in-memory operator caches (exact baselines and ablations) ---------------------


@dataclass(frozen=True)
class CacheKeyConfig:
    inputs: bool = True  # input artifact content hashes
    versions: bool = True  # snapshot / index / model versions
    # "none": access policy not in the key; "scope": the scope's whole policy version;
    # "precise": only the revocations the operator's own result can depend on.
    policy: str = "none"
    # What to do with a hit under the current revocations: "none" serves it as is, "postfilter"
    # drops revoked evidence from it, "provenance" rejects it if any of its evidence is revoked.
    on_hit: str = "none"


@dataclass(frozen=True)
class CacheEntry:
    evidence: tuple[Evidence, ...]
    revoked: frozenset[str]  # sources hidden from the computation


def accept_hit(
    entry: CacheEntry, cfg: CacheKeyConfig, revoked: frozenset[str]
) -> tuple[Evidence, ...] | None:
    """The evidence to serve from a hit, or None to recompute."""
    if cfg.on_hit == "postfilter":
        return tuple(e for e in entry.evidence if e.source_id not in revoked)
    if cfg.on_hit == "provenance":
        if not entry.revoked <= revoked:  # a source hidden then is readable now
            return None
        if any(e.source_id in revoked for e in entry.evidence):
            return None
    return entry.evidence


def _registry(ops: Sequence[Operator[Any]]) -> dict[tuple[Any, ...], Operator[Any]]:
    out = {}
    for op in ops:
        b = op.bound_versions
        out[(op.name, b.source_snapshot, b.index_version, b.model_version)] = op
    return out


def _art(
    key: str,
    op: Operator[Any],
    node: Node,
    inputs: Sequence[Artifact],
    ev: tuple[Evidence, ...],
    now: datetime,
) -> Artifact:
    return Artifact(
        signature=key,
        operator=op.name,
        operator_version=op.version,
        output_contract=op.output_contract,
        access_scope=node.access_scope,
        access_policy_version="n/a",
        source_snapshot=node.source_snapshot,
        index_version=node.index_version,
        model_version=node.model_version,
        input_signatures=tuple(a.signature for a in inputs),
        evidence=ev,
        artifact_hash=compute_artifact_hash(op.output_contract, ev),
        created_at=now,
    )


async def run_plan_cached(
    plan: Plan,
    registry: dict[tuple[Any, ...], Operator[Any]],
    cache: dict[str, CacheEntry] | None,
    cfg: CacheKeyConfig,
    policy: AccessPolicy,
) -> tuple[Artifact, int, int, int]:
    """Execute `plan`, reusing from `cache` by the configured key. Returns
    (output artifact, executed nodes, reused nodes, executed retrieval ops)."""
    now = datetime.now(UTC)
    done: dict[str, Artifact] = {}
    executed = reused = retrieval = 0

    async def resolve(node: Node) -> tuple[Artifact, bool | None]:
        """(artifact, reused?) with reused=None for a gated-off (skipped) node."""
        op = registry[(node.operator, node.source_snapshot, node.index_version, node.model_version)]
        inputs = [done[i] for i in node.input_ids]
        if node.skip_if_nonempty is not None and done[node.skip_if_nonempty].evidence:
            empty: tuple[Evidence, ...] = ()
            return _art("skipped", op, node, inputs, empty, now), None
        key_parts: dict[str, Any] = {
            "op": node.operator,
            "params": node.canonical_parameters,
            "scope": node.access_scope,
        }
        if cfg.inputs:
            key_parts["inputs"] = [a.artifact_hash for a in inputs]
        if cfg.versions:
            key_parts["versions"] = [node.source_snapshot, node.index_version, node.model_version]
        if cfg.policy == "scope":
            key_parts["policy"] = policy.version(node.access_scope)
        elif cfg.policy == "precise":
            deps = op.access_dependencies(
                op.parse_params(node.canonical_parameters),
                node.access_scope,
                policy.revoked_sources(node.access_scope),
            )
            key_parts["policy"] = sorted(deps)
        key = hash_canonical("bench-cache", key_parts)
        revoked = policy.revoked_sources(node.access_scope)
        entry = cache.get(key) if cache is not None else None
        hit = accept_hit(entry, cfg, revoked) if entry is not None else None
        if hit is not None:
            ev = hit
            was_reused = True
        else:
            ctx = ExecutionContext(
                signature=key,
                access_scope=node.access_scope,
                now=now,
                excluded_sources=revoked,
            )
            ev = tuple(await op.run(op.parse_params(node.canonical_parameters), inputs, ctx))
            if cache is not None:
                cache[key] = CacheEntry(ev, revoked)
            was_reused = False
        return _art(key, op, node, inputs, ev, now), was_reused

    for layer in plan.layers():
        results = await asyncio.gather(*(resolve(n) for n in layer))
        for node, (art, was_reused) in zip(layer, results, strict=True):
            done[node.id] = art
            if was_reused is None:
                continue  # skipped
            if was_reused:
                reused += 1
            else:
                executed += 1
                retrieval += node.operator in RETRIEVERS
    return done[plan.output_id], executed, reused, retrieval


class CacheSystem:
    def __init__(self, env: Env, name: str, cfg: CacheKeyConfig) -> None:
        self.env = env
        self.name = name
        self.cfg = cfg
        self.registry = _registry(env.operators())
        self.cache: dict[str, CacheEntry] = {}

    async def reset(self) -> None:
        self.cache = {}

    async def turn(self, intent: Intent, state: WorldState) -> TurnOutcome:
        plan = self.env.snapshots[state.snapshot].planner.build(intent)
        t0 = time.perf_counter()
        out, ex, ru, rt = await run_plan_cached(
            plan, self.registry, self.cache, self.cfg, state.policy
        )
        return TurnOutcome(out.evidence, ex, ru, rt, time.perf_counter() - t0)


# -- semantic (answer-level) cache ----------------------------------------------------------


class SemanticCacheSystem:
    def __init__(self, env: Env, threshold: float = 0.95, name: str | None = None) -> None:
        self.env = env
        self.threshold = threshold
        self.name = name or f"semantic@{threshold:g}"
        self.registry = _registry(env.operators())
        self.entries: list[tuple[tuple[float, ...], tuple[Evidence, ...]]] = []

    async def reset(self) -> None:
        self.entries = []

    async def turn(self, intent: Intent, state: WorldState) -> TurnOutcome:
        t0 = time.perf_counter()
        (q,) = await self.env.embedder.embed([render_question(intent)])
        q = l2_normalize(q)
        best, best_ev = -1.0, None
        for v, ev in self.entries:
            s = math.fsum(a * b for a, b in zip(q, v, strict=True))
            if s > best:
                best, best_ev = s, ev
        if best_ev is not None and best >= self.threshold:
            n = len(self.env.snapshots[state.snapshot].planner.build(intent).nodes)
            return TurnOutcome(best_ev, 0, n, 0, time.perf_counter() - t0)
        plan = self.env.snapshots[state.snapshot].planner.build(intent)
        out, ex, ru, rt = await run_plan_cached(
            plan, self.registry, None, CacheKeyConfig(), state.policy
        )
        self.entries.append((q, out.evidence))
        return TurnOutcome(out.evidence, ex, ru, rt, time.perf_counter() - t0)


# -- SSC-style validated evidence cache -----------------------------------------------------


@dataclass
class _MemoryEntry:
    query: tuple[float, ...]  # normalized query embedding
    chunks: tuple[Evidence, ...]


class SSCSystem:
    """A validated evidence cache in the style of SSC (Verma et al., EMNLP 2026 Industry).

    Per retrieval step: chunks from earlier steps of the same operator and company whose query
    embedding is within cosine `threshold`; revoked chunks are dropped (access gate); any
    outdated chunk triggers fresh retrieval (freshness gate); a hit needs top_k valid chunks,
    served by the score recorded at admission. Fusion, rerank and merge always run fresh."""

    def __init__(self, env: Env, threshold: float) -> None:
        self.env = env
        self.threshold = threshold
        self.name = f"ssc@{threshold:g}"
        self.registry = _registry(env.operators())
        self.memory: dict[tuple[str, str | None, str], list[_MemoryEntry]] = {}
        self._qvec: dict[str, tuple[float, ...]] = {}
        self.versions = {
            k: {d.source_id: d.source_version for d in snap.corpus.documents}
            for k, snap in env.snapshots.items()
        }

    async def reset(self) -> None:
        self.memory = {}

    async def _embed(self, text: str) -> tuple[float, ...]:
        if text not in self._qvec:
            (v,) = await self.env.embedder.embed([text])
            self._qvec[text] = tuple(l2_normalize(v))
        return self._qvec[text]

    def _lookup(
        self,
        key: tuple[str, str | None, str],
        q: tuple[float, ...],
        top_k: int,
        revoked: frozenset[str],
        current: dict[str, str],
    ) -> tuple[Evidence, ...] | None:
        chunks: dict[tuple[str, int, int], Evidence] = {}
        for entry in self.memory.get(key, []):
            if math.fsum(a * b for a, b in zip(q, entry.query, strict=True)) >= self.threshold:
                for e in entry.chunks:
                    chunks.setdefault((e.source_id, e.span.start, e.span.end), e)
        if not chunks:
            return None
        if any(current.get(e.source_id) != e.source_version for e in chunks.values()):
            return None  # freshness gate: stale chunks trigger fresh retrieval
        valid = [e for e in chunks.values() if e.source_id not in revoked]  # access gate
        if len(valid) < top_k:
            return None
        valid.sort(key=lambda e: (-e.score, e.source_id, e.span.start))
        return tuple(valid[:top_k])

    async def turn(self, intent: Intent, state: WorldState) -> TurnOutcome:
        plan = self.env.snapshots[state.snapshot].planner.build(intent)
        t0 = time.perf_counter()
        now = datetime.now(UTC)
        current = self.versions[state.snapshot]
        done: dict[str, Artifact] = {}
        executed = reused = retrieval = 0

        async def resolve(node: Node) -> tuple[Artifact, bool | None]:
            op = self.registry[
                (node.operator, node.source_snapshot, node.index_version, node.model_version)
            ]
            inputs = [done[i] for i in node.input_ids]
            if node.skip_if_nonempty is not None and done[node.skip_if_nonempty].evidence:
                return _art("skipped", op, node, inputs, (), now), None
            params = op.parse_params(node.canonical_parameters)
            revoked = state.policy.revoked_sources(node.access_scope)
            if node.operator in RETRIEVERS:
                assert isinstance(params, (BM25Params, DenseParams))
                key = (node.operator, params.entity, node.access_scope)
                q = await self._embed(params.query)
                hit = self._lookup(key, q, params.top_k, revoked, current)
                if hit is not None:
                    return _art("ssc-hit", op, node, inputs, hit, now), True
            ctx = ExecutionContext(
                signature=hash_canonical("ssc", node.canonical_parameters),
                access_scope=node.access_scope,
                now=now,
                excluded_sources=revoked,
            )
            ev = tuple(await op.run(params, inputs, ctx))
            if node.operator in RETRIEVERS:
                self.memory.setdefault(key, []).append(_MemoryEntry(q, ev))
            return _art("ssc-run", op, node, inputs, ev, now), False

        for layer in plan.layers():
            results = await asyncio.gather(*(resolve(n) for n in layer))
            for node, (art, was_reused) in zip(layer, results, strict=True):
                done[node.id] = art
                if was_reused is None:
                    continue
                if was_reused:
                    reused += 1
                else:
                    executed += 1
                    retrieval += node.operator in RETRIEVERS
        out = done[plan.output_id]
        return TurnOutcome(out.evidence, executed, reused, retrieval, time.perf_counter() - t0)


# -- conversational hybrid RAG (no planner) -------------------------------------------------


class ConversationalHybridSystem:
    name = "conv_hybrid"

    def __init__(self, env: Env, per_slot_k: int = 3) -> None:
        self.env = env
        self.per_slot_k = per_slot_k
        self.registry = _registry(env.operators())

    async def reset(self) -> None:
        return None

    async def turn(self, intent: Intent, state: WorldState) -> TurnOutcome:
        s = self.env.snapshots[state.snapshot]
        q = render_question(intent)
        slots = len(intent.entities) * (len(intent.dimensions) + len(intent.constraints))
        k = min(100, self.per_slot_k * slots)
        common: dict[str, Any] = {
            "access_scope": self.env.scope,
            "output_contract": "ranked_passages",
        }
        plan = Plan(
            nodes=(
                Node(
                    id="lex",
                    operator="bm25",
                    canonical_parameters=BM25Params(query=q, top_k=k).model_dump(mode="json"),
                    source_snapshot=s.bm25.snapshot_id,
                    index_version=s.bm25.version,
                    model_version=None,
                    **common,
                ),
                Node(
                    id="dense",
                    operator="dense",
                    canonical_parameters=DenseParams(query=q, top_k=k).model_dump(mode="json"),
                    source_snapshot=s.dense.snapshot_id,
                    index_version=s.dense.version,
                    model_version=s.dense.model_version,
                    **common,
                ),
                Node(
                    id="fused",
                    operator="rrf",
                    canonical_parameters=RRFParams(top_k=k).model_dump(mode="json"),
                    input_ids=("lex", "dense"),
                    source_snapshot=None,
                    index_version=None,
                    model_version=None,
                    **common,
                ),
            ),
            output_id="fused",
        )
        t0 = time.perf_counter()
        out, ex, ru, rt = await run_plan_cached(
            plan, self.registry, None, CacheKeyConfig(), state.policy
        )
        return TurnOutcome(out.evidence, ex, ru, rt, time.perf_counter() - t0)


def all_systems(env: Env) -> list[System]:
    return [
        DejaRAGSystem(env),
        DejaRAGSystem(env, reuse=False, name="full"),
        DejaRAGSystem(env, name="dq_coarse_policy", precise_access=False),
        DejaRAGSystem(env, name="dq_no_memcache", cache_size=0),
        DejaRAGSystem(env, name="dq_no_sufficiency", sufficiency=False),
        DejaRAGSystem(env, name="dq_dense_basis", dense_basis=True),
        DejaRAGSystem(env, reuse=False, name="full_dense_basis", dense_basis=True),
        CacheSystem(env, "exact_naive", CacheKeyConfig(inputs=True, versions=False)),
        CacheSystem(env, "exact_versioned", CacheKeyConfig(inputs=True, versions=True)),
        CacheSystem(env, "exact_scope", CacheKeyConfig(policy="scope")),
        CacheSystem(env, "exact_postfilter", CacheKeyConfig(on_hit="postfilter")),
        CacheSystem(env, "exact_provenance", CacheKeyConfig(on_hit="provenance")),
        SemanticCacheSystem(env, 0.95),
        ConversationalHybridSystem(env),
        *(SSCSystem(env, t) for t in (0.90, 0.95, 0.99)),
        CacheSystem(
            env, "abl_no_deps", CacheKeyConfig(inputs=False, versions=True, policy="precise")
        ),
        CacheSystem(
            env, "abl_no_versions", CacheKeyConfig(inputs=True, versions=False, policy="precise")
        ),
        CacheSystem(
            env, "abl_dq_keys", CacheKeyConfig(inputs=True, versions=True, policy="precise")
        ),
    ]
