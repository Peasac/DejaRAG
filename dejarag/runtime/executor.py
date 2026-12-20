"""Async DAG executor with signature-based reuse.

For each topological layer, independent nodes are resolved concurrently:
    compute signature from (node, operator version, input artifact hashes)
    -> look up artifact -> validate -> reuse, or execute (with timeout) and store.

Access: the principal must hold every scope in the plan (checked before anything runs); the
scope's access-policy version is part of each signature; revoked sources are excluded from
retrieval, re-checked on every reuse, and asserted absent from every new artifact.

`reuse=False` is full re-execution with the same planner. It still writes to the store, and the
store raises DeterminismViolation if a signature ever yields different content.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from dejarag.canonical import hash_canonical
from dejarag.evidence.access import AccessControl, AccessDenied, check_access
from dejarag.evidence.models import Artifact, Evidence, compute_artifact_hash
from dejarag.evidence.store import EvidenceStore
from dejarag.operators.base import BoundVersions, ExecutionContext, Operator
from dejarag.runtime.models import FreshnessPolicy, Node, Plan, PlanValidationError
from dejarag.runtime.signature import node_signature
from dejarag.runtime.validate import ReuseContext, reuse_rejection_reason, revocation_basis_ok


class NodeStatus(StrEnum):
    EXECUTED = "executed"
    REUSED = "reused"
    SKIPPED = "skipped"  # gated off (e.g. existing evidence was sufficient)
    PATCHED = "patched"  # an earlier version's result, updated by searching only changed sources


@dataclass(frozen=True)
class NodeTrace:
    node_id: str
    operator: str
    signature: str
    status: NodeStatus
    reuse_rejected: str | None = None  # why a signature hit was not reused, if it wasn't


@dataclass(frozen=True)
class ExecutionResult:
    plan: Plan
    artifacts: Mapping[str, Artifact]  # by plan-local node id
    trace: tuple[NodeTrace, ...]

    @property
    def output(self) -> Artifact:
        return self.artifacts[self.plan.output_id]

    def ids_with(self, status: NodeStatus) -> set[str]:
        return {t.node_id for t in self.trace if t.status is status}

    @property
    def executed(self) -> set[str]:
        return self.ids_with(NodeStatus.EXECUTED)

    @property
    def reused(self) -> set[str]:
        return self.ids_with(NodeStatus.REUSED)


OperatorKey = tuple[str, str | None, str | None, str | None]


def operator_key(name: str, v: BoundVersions) -> OperatorKey:
    return (name, v.source_snapshot, v.index_version, v.model_version)


def access_fingerprint(scope: str, revoked: frozenset[str]) -> str:
    """Same formula as AccessPolicy.version, so the coarse mode reproduces it exactly."""
    return hash_canonical("access", {"scope": scope, "revoked": sorted(revoked)})


@dataclass(frozen=True)
class _ScopeView:
    version: str
    revoked: frozenset[str]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Executor:
    def __init__(
        self,
        store: EvidenceStore,
        operators: Iterable[Operator[Any]],
        policy: AccessControl,
        *,
        node_timeout_s: float = 30.0,
        clock: Callable[[], datetime] = _utcnow,
        precise_access: bool = True,
    ) -> None:
        # Versioned registry: the same operator name may be bound to several snapshots
        # (e.g. old and new index after a source update). Nodes are routed by their
        # declared versions; there is no "closest match".
        self._registry: dict[OperatorKey, Operator[Any]] = {}
        for op in operators:
            key = operator_key(op.name, op.bound_versions)
            if key in self._registry:
                raise ValueError(f"duplicate operator registration: {key}")
            self._registry[key] = op
        self._names = {k[0] for k in self._registry}
        self.store = store
        self.policy = policy
        # precise_access: a node's signature carries only the revocations its own result can
        # depend on (Operator.access_dependencies). False = the whole scope's policy version
        # (coarse; any revocation invalidates every artifact in the scope).
        self.precise_access = precise_access
        self.node_timeout_s = node_timeout_s
        self.clock = clock

    def operator_for(self, node: Node) -> Operator[Any]:
        if node.operator not in self._names:
            raise PlanValidationError(f"node {node.id!r}: unknown operator {node.operator!r}")
        key = (node.operator, node.source_snapshot, node.index_version, node.model_version)
        op = self._registry.get(key)
        if op is None:
            raise PlanValidationError(
                f"node {node.id!r}: declared versions do not match any registered "
                f"{node.operator!r} operator (snapshot/index/model not available)"
            )
        return op

    def check_plan(self, plan: Plan) -> None:
        """Static checks against the operator registry. Raises PlanValidationError."""
        for n in plan.nodes:
            op = self.operator_for(n)
            if n.output_contract != op.output_contract:
                raise PlanValidationError(f"node {n.id!r}: output contract mismatch")
            k = len(n.input_ids)
            if k < op.min_inputs or (op.max_inputs is not None and k > op.max_inputs):
                raise PlanValidationError(f"node {n.id!r}: bad input arity {k}")
            try:
                op.parse_params(n.canonical_parameters)
            except ValueError as exc:
                raise PlanValidationError(f"node {n.id!r}: {exc}") from exc

    async def execute(self, plan: Plan, *, principal: str, reuse: bool = True) -> ExecutionResult:
        """Execute `plan` on behalf of `principal`. Fails closed (AccessDenied) before any
        reuse or execution if the principal may not read every scope the plan touches."""
        self.check_plan(plan)
        scopes = {n.access_scope for n in plan.nodes}
        for scope in sorted(scopes):
            check_access(self.policy, principal, scope)
        # One consistent view of the policy for the whole plan: revoked sources are read once
        # per scope and the fingerprint is derived from that same set.
        views = {}
        for s in scopes:
            revoked = frozenset(self.policy.revoked_sources(s))
            views[s] = _ScopeView(access_fingerprint(s, revoked), revoked)
        artifacts: dict[str, Artifact] = {}
        traces: list[NodeTrace] = []
        for layer in plan.layers():
            async with asyncio.TaskGroup() as tg:
                tasks = [
                    tg.create_task(
                        self._resolve(n, artifacts, views[n.access_scope], principal, reuse)
                    )
                    for n in layer
                ]
            for node, task in zip(layer, tasks, strict=True):
                artifact, trace = task.result()
                artifacts[node.id] = artifact
                traces.append(trace)
        return ExecutionResult(plan=plan, artifacts=artifacts, trace=tuple(traces))

    @staticmethod
    def _artifact(
        node: Node,
        op: Operator[Any],
        sig: str,
        access_fp: str,
        inputs: Sequence[Artifact],
        evidence: tuple[Evidence, ...],
        now: datetime,
    ) -> Artifact:
        return Artifact(
            signature=sig,
            operator=op.name,
            operator_version=op.version,
            output_contract=op.output_contract,
            access_scope=node.access_scope,
            access_policy_version=access_fp,
            source_snapshot=node.source_snapshot,
            index_version=node.index_version,
            model_version=node.model_version,
            input_signatures=tuple(a.signature for a in inputs),
            evidence=evidence,
            artifact_hash=compute_artifact_hash(op.output_contract, evidence),
            created_at=now,
        )

    async def _resolve_by_basis(
        self,
        node: Node,
        op: Operator[Any],
        params: Any,
        inputs: Sequence[Artifact],
        view: _ScopeView,
        principal: str,
        reuse: bool,
    ) -> tuple[Artifact, NodeTrace]:
        """Reuse across revocations for operators with `revocation_reuse`.

        Claim: if a result R was computed as the top-k of the sources visible while A was
        revoked, scores do not depend on which other sources are visible, and now B is revoked
        with A <= B and no source of R in B, then R is the top-k of the sources visible now.
        (Every source visible now was visible then and ranked below R's members, or R had fewer
        than k members and no other source qualified.) Restorations (A not <= B) recompute.
        A and B are restricted to the operator's access_dependencies (e.g. its entity domain),
        since sources outside it are never candidates.

        Each executed result is stored under its exact signature (with the revoked set B)
        plus a basis row (family, B). Evidence provenance uses the family signature, so a reused
        result is identical to a fresh one, field for field.
        """
        hashes = [a.artifact_hash for a in inputs]
        family = node_signature(
            node, op.version, hashes, access_fingerprint(node.access_scope, frozenset())
        )
        # Only revocations the result can depend on (e.g. inside the step's entity domain);
        # sources outside the domain are never candidates, so they cannot change the top-k.
        # This makes the rule at least as permissive as the domain rule alone.
        relevant = frozenset(op.access_dependencies(params, node.access_scope, view.revoked))
        access_fp = access_fingerprint(node.access_scope, relevant)
        sig = node_signature(node, op.version, hashes, access_fp)
        rejected: str | None = None
        if reuse:
            may_read = self.policy.can_read(principal, node.access_scope)
            candidates = await self.store.revocation_candidates(family)
            candidates.sort(key=lambda c: (c[1] != relevant, c[0]))  # exact match first
            for cand_sig, basis in candidates:
                if not revocation_basis_ok(basis, relevant):
                    rejected = rejected or "restored_source"
                    continue
                try:
                    cached = await self.store.get_artifact(cand_sig)
                except ValueError:
                    rejected = "corrupt"
                    continue
                if cached is None:
                    continue
                expected_fp = access_fingerprint(node.access_scope, basis)
                if cached.access_policy_version != expected_fp:
                    rejected = "revocation_basis"
                    continue
                now = self.clock()
                last_verified = (
                    await self.store.last_verified_at(cand_sig)
                    if node.freshness_policy is FreshnessPolicy.TTL
                    else None
                )
                rctx = ReuseContext(
                    signature=cand_sig,
                    inputs=inputs,
                    access_policy_version=expected_fp,
                    revoked_sources=view.revoked,
                    principal_may_read=may_read,
                    now=now,
                    last_verified_at=last_verified,
                )
                reason = reuse_rejection_reason(node, op, cached, rctx)
                if reason is None:
                    await self.store.touch(cand_sig, now)
                    return cached, NodeTrace(node.id, node.operator, cand_sig, NodeStatus.REUSED)
                rejected = reason

        now = self.clock()
        ctx = ExecutionContext(
            signature=family,
            access_scope=node.access_scope,
            now=now,
            excluded_sources=view.revoked,
        )
        status = NodeStatus.EXECUTED
        patch = None
        if reuse and self.policy.can_read(principal, node.access_scope):
            patch = await self._previous_version_result(node, op, hashes, relevant, view)
        if patch is not None:
            previous, changed = patch
            run = op.run_incremental(params, previous, changed, ctx)
            status = NodeStatus.PATCHED
        else:
            run = op.run(params, inputs, ctx)
        evidence = tuple(await asyncio.wait_for(run, timeout=self.node_timeout_s))
        leaked = {e.source_id for e in evidence} & view.revoked
        if leaked:
            raise AccessDenied(f"node {node.id!r} returned revoked sources {sorted(leaked)}")
        artifact = self._artifact(node, op, sig, access_fp, inputs, evidence, now)
        await self.store.put_artifact(artifact)
        await self.store.put_revocation_basis(sig, family, relevant)
        return artifact, NodeTrace(node.id, node.operator, sig, status, rejected)

    async def _previous_version_result(
        self,
        node: Node,
        op: Operator[Any],
        hashes: Sequence[str],
        relevant: frozenset[str],
        view: _ScopeView,
    ) -> tuple[Sequence[Evidence], frozenset[str]] | None:
        """An exact result from an earlier data version that a search over only the changed
        sources can bring up to date, with those changed sources.

        Claim (independent scores): let R be the top-k of the sources visible at version V
        under revoked set A. If every source changed since V is named in C, A <= B (revoked
        now) and R contains nothing in C or B, then every source visible now is either in C,
        or was visible at V with the same score and ranked below R. So the top-k now is the
        top-k of R together with the top-k of the visible sources in C.
        """
        for bound, changed in op.update_history():
            old_node = node.model_copy(
                update={
                    "source_snapshot": bound.source_snapshot,
                    "index_version": bound.index_version,
                    "model_version": bound.model_version,
                }
            )
            old_family = node_signature(
                old_node, op.version, hashes, access_fingerprint(node.access_scope, frozenset())
            )
            candidates = await self.store.revocation_candidates(old_family)
            candidates.sort(key=lambda c: (c[1] != relevant, c[0]))
            for cand_sig, basis in candidates:
                if not revocation_basis_ok(basis, relevant):
                    continue
                try:
                    cached = await self.store.get_artifact(cand_sig)
                except ValueError:
                    continue
                if cached is None or cached.access_policy_version != access_fingerprint(
                    node.access_scope, basis
                ):
                    continue
                sources = {e.source_id for e in cached.evidence}
                if sources & (changed | view.revoked):
                    continue
                return cached.evidence, changed
        return None

    async def _resolve(
        self,
        node: Node,
        done: Mapping[str, Artifact],
        view: _ScopeView,
        principal: str,
        reuse: bool,
    ) -> tuple[Artifact, NodeTrace]:
        op = self.operator_for(node)
        inputs = [done[i] for i in node.input_ids]
        params = op.parse_params(node.canonical_parameters)
        if self.precise_access and op.revocation_reuse and node.skip_if_nonempty is None:
            return await self._resolve_by_basis(node, op, params, inputs, view, principal, reuse)
        deps = (
            op.access_dependencies(params, node.access_scope, view.revoked)
            if self.precise_access
            else view.revoked
        )
        access_fp = access_fingerprint(node.access_scope, deps)
        gate: str | None = None
        if node.skip_if_nonempty is not None:
            gate = "skip" if done[node.skip_if_nonempty].evidence else "run"
        sig = node_signature(
            node, op.version, [a.artifact_hash for a in inputs], access_fp, gate=gate
        )
        if gate == "skip":
            skipped = self._artifact(node, op, sig, access_fp, inputs, (), self.clock())
            return skipped, NodeTrace(node.id, node.operator, sig, NodeStatus.SKIPPED)

        rejected: str | None = None
        if reuse:
            try:
                cached = await self.store.get_artifact(sig)
            except ValueError:  # stored manifest fails its integrity check
                cached, rejected = None, "corrupt"
            if cached is not None:
                now = self.clock()
                last_verified = (
                    await self.store.last_verified_at(sig)
                    if node.freshness_policy is FreshnessPolicy.TTL
                    else None
                )
                rctx = ReuseContext(
                    signature=sig,
                    inputs=inputs,
                    access_policy_version=access_fp,
                    revoked_sources=view.revoked,
                    principal_may_read=self.policy.can_read(principal, node.access_scope),
                    now=now,
                    last_verified_at=last_verified,
                )
                rejected = reuse_rejection_reason(node, op, cached, rctx)
                if rejected is None:
                    await self.store.touch(sig, now)
                    return cached, NodeTrace(node.id, node.operator, sig, NodeStatus.REUSED)

        now = self.clock()
        ctx = ExecutionContext(
            signature=sig,
            access_scope=node.access_scope,
            now=now,
            excluded_sources=view.revoked,
        )
        evidence = tuple(
            await asyncio.wait_for(op.run(params, inputs, ctx), timeout=self.node_timeout_s)
        )
        leaked = {e.source_id for e in evidence} & view.revoked
        if leaked:  # operator bug: never store or return revoked content
            raise AccessDenied(f"node {node.id!r} returned revoked sources {sorted(leaked)}")
        artifact = self._artifact(node, op, sig, access_fp, inputs, evidence, now)
        await self.store.put_artifact(artifact)
        return artifact, NodeTrace(node.id, node.operator, sig, NodeStatus.EXECUTED, rejected)
