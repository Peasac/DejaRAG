"""Common operator contract: typed params in, Evidence list out, declared output contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel

from dejarag.canonical import canonicalize
from dejarag.evidence.corpus import Passage
from dejarag.evidence.models import Artifact, CoverageType, Evidence

P = TypeVar("P", bound=BaseModel)


@dataclass(frozen=True)
class ExecutionContext:
    signature: str  # signature of the node being executed
    access_scope: str
    now: datetime
    excluded_sources: frozenset[str] = frozenset()  # revoked in this scope; never return


@dataclass(frozen=True)
class BoundVersions:
    """The versions an operator instance is actually bound to. Nodes must declare the same."""

    source_snapshot: str | None
    index_version: str | None
    model_version: str | None


class ParameterError(ValueError):
    pass


class Operator(ABC, Generic[P]):
    name: ClassVar[str]
    version: str  # bump whenever behaviour changes; part of every signature (may be per instance)
    output_contract: ClassVar[str]
    params_model: ClassVar[type[BaseModel]]
    min_inputs: ClassVar[int] = 0
    max_inputs: ClassVar[int | None] = 0
    # Opt-in, per instance. True only if the result is the top-k of the visible sources under
    # a deterministic order whose scores do not depend on which other sources are visible
    # (e.g. exact vector similarity; not BM25, not approximate nearest-neighbour search). Then
    # revoking sources outside a result cannot change it, and the executor may reuse a result
    # across such revocations (see Executor._resolve_by_basis). Claiming it falsely allows
    # results that differ from a fresh search.
    revocation_reuse: bool = False

    @property
    @abstractmethod
    def bound_versions(self) -> BoundVersions: ...

    def parse_params(self, raw: dict[str, Any]) -> P:
        """Validate params and require that they are already in canonical form.

        Rejecting non-canonical input (instead of silently normalizing) keeps the signature
        computed from `raw` equal to the one computed from the parsed params.
        """
        params = self.params_model.model_validate(raw)
        if canonicalize(params.model_dump(mode="python")) != canonicalize(raw):
            raise ParameterError(f"{self.name}: parameters are not canonical: {raw!r}")
        return params  # type: ignore[return-value]

    def access_dependencies(
        self, params: P, access_scope: str, revoked: frozenset[str]
    ) -> frozenset[str]:
        """The revoked sources this node's *own* result can depend on.

        Default: all of them (conservative). Operators that only transform their inputs return
        frozenset(), since revocations reach them through input hashes. Retrievers return the
        revoked sources inside their candidate domain. Under-reporting here would allow stale
        reuse, so override only with a proof that excluded sources outside the returned set
        cannot change the result.
        """
        return revoked

    def update_history(self) -> Sequence[tuple[BoundVersions, frozenset[str]]]:
        """Earlier versions of this operator's data, most recent first, each with the sources
        changed (added, edited or deleted) since then. Used only with `revocation_reuse`, to
        patch a result from an earlier version (Executor._resolve_by_basis). Default: none."""
        return ()

    async def run_incremental(
        self,
        params: P,
        previous: Sequence[Evidence],
        changed: frozenset[str],
        ctx: ExecutionContext,
    ) -> Sequence[Evidence]:
        """The result for the current data, given `previous` (an exact result for an earlier
        version that contains none of `changed`): the top-k of `previous` together with the
        best `changed` sources. Only operators that return `update_history` implement it."""
        raise NotImplementedError

    @abstractmethod
    async def run(
        self, params: P, inputs: Sequence[Artifact], ctx: ExecutionContext
    ) -> Sequence[Evidence]: ...


RANKED_PASSAGES = "ranked_passages"


def passage_evidence(
    passage: Passage, *, score: float, coverage: CoverageType, ctx: ExecutionContext
) -> Evidence:
    """Evidence in the shared span format, attributed to the executing node."""
    return Evidence(
        source_id=passage.source_id,
        source_version=passage.source_version,
        span=passage.span,
        content_hash=passage.content_hash,
        retrieval_node_id=ctx.signature,
        score=score,
        coverage_type=coverage,
        created_at=ctx.now,
    )


def rank(scored: list[tuple[Passage, float]], top_k: int) -> list[tuple[Passage, float]]:
    """Deterministic ranking: score desc, then (source_id, span start)."""
    scored.sort(key=lambda ps: (-ps[1], ps[0].source_id, ps[0].span.start))
    return scored[:top_k]
