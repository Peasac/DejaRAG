"""SEC filings demo: the API over two real 10-K snapshots, with admin actions.

    uv run python -m deltaquery.demo            # then: cd web && npm run dev

What it adds to the plain API (deltaquery.api):
- two snapshots per company (the older and the newer 10-K) and a switch between them;
- revoking and restoring single 10-K sections;
- for each turn, what an exact cache that ignores permissions would have done on the same plan
  (searches, and whether it would have cited a revoked section). Display only: it never feeds
  the answer, the evidence store or any reuse decision.

Same placeholder authentication as the API: local use only. Admin actions require the
principal `admin`.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel

from deltaquery.api.app import Principal, create_app
from deltaquery.canonical import hash_canonical
from deltaquery.compiler.compiler import IntentCompiler
from deltaquery.evidence.access import AccessPolicy
from deltaquery.evidence.corpus import Corpus, PassageSet
from deltaquery.evidence.models import Evidence
from deltaquery.evidence.store import EvidenceStore
from deltaquery.llm.base import StructuredLLM
from deltaquery.operators.embedding import Embedder
from deltaquery.runtime.answer import FactAnswerGenerator, SpanResolver
from deltaquery.runtime.executor import Executor, NodeStatus
from deltaquery.session import Session, Turn

DEMO_COMPANIES = ("aapl", "msft", "googl", "amzn", "nvda", "jpm")
ANALYST, INTERN, ADMIN = "analyst", "intern", "admin"
RETRIEVERS = frozenset({"bm25", "dense"})

ITEM_NAMES = {
    "front": "Cover and contents",
    "item1": "Item 1. Business",
    "item1a": "Item 1A. Risk factors",
    "item1b": "Item 1B. Unresolved staff comments",
    "item1c": "Item 1C. Cybersecurity",
    "item2": "Item 2. Properties",
    "item3": "Item 3. Legal proceedings",
    "item4": "Item 4. Mine safety",
    "item5": "Item 5. Market for equity",
    "item6": "Item 6. Reserved",
    "item7": "Item 7. Management's discussion (MD&A)",
    "item7a": "Item 7A. Market risk",
    "item8": "Item 8. Financial statements",
    "item9": "Item 9. Accountant changes",
    "item9a": "Item 9A. Controls and procedures",
    "item9b": "Item 9B. Other information",
    "item9c": "Item 9C. Foreign jurisdictions",
    "item10": "Item 10. Directors and officers",
    "item11": "Item 11. Executive compensation",
    "item12": "Item 12. Security ownership",
    "item13": "Item 13. Relationships",
    "item14": "Item 14. Accountant fees",
    "item15": "Item 15. Exhibits",
    "item16": "Item 16. Summary",
}


def section_name(source_id: str) -> str:
    code = source_id.rsplit("-", 1)[-1]
    return ITEM_NAMES.get(code, code)


def output_key(evidence: Sequence[Evidence]) -> str:
    """Ordered passages of a result; the same identity the benchmark compares."""
    return hash_canonical(
        "bench-output",
        [[e.source_id, e.source_version, e.span.start, e.span.end] for e in evidence],
    )


class MultiResolver(SpanResolver):
    """Verified text for evidence from any of several snapshots (keys include the version)."""

    def __init__(self, passage_sets: Iterable[PassageSet]) -> None:
        self._by_key = {
            (p.source_id, p.source_version, p.span.start, p.span.end): p
            for ps in passage_sets
            for p in ps.passages
        }


class Comparison(BaseModel):
    version: int
    snapshot: int
    searches_full: int  # every search step in the plan
    searches_deltaquery: int
    searches_exact_cache: int  # exact cache with versions, ignores permissions
    exact_cache_revoked_sources: list[str]  # revoked sections it would have cited
    exact_cache_revoked_passages: int
    exact_cache_same_output: bool  # same ordered evidence as DeltaQuery's (= a fresh run)


class SourceState(BaseModel):
    source_id: str
    name: str
    revoked: bool


class CompanyState(BaseModel):
    id: str
    name: str
    fiscal_years: dict[int, str]
    sources: list[SourceState]


class DemoState(BaseModel):
    scope: str
    snapshot: int
    snapshot_labels: dict[int, str]
    metrics: list[str]
    companies: list[CompanyState]
    principals: dict[str, str]
    examples: list[str]


class SourceAction(BaseModel):
    source_id: str


class SnapshotAction(BaseModel):
    snapshot: int


class DemoSession(Session):
    """A session that always plans against the demo's current snapshot and records, per turn,
    the exact-cache comparison. One demo-wide lock orders turns and admin actions, so a
    snapshot switch or revocation never lands in the middle of a turn."""

    def __init__(self, demo: EdgarDemo, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.demo = demo
        self.comparisons: dict[int, Comparison] = {}

    async def ask(self, text: str, *, expected_version: int | None = None) -> Turn:
        async with self.demo.lock:
            snap = self.demo.snapshot
            self.planner = self.demo.env.snapshots[snap].planner
            if isinstance(self.generator, FactAnswerGenerator):
                self.generator.context = self.demo.contexts.get(snap, {})
            turn = await super().ask(text, expected_version=expected_version)
            self.comparisons[turn.trace.version] = await self.demo.compare(turn, snap)
            return turn


@dataclass
class EdgarDemo:
    """The `deltaquery.api.app.Backend` for the demo."""

    env: Any  # deltaquery.eval.systems.Env
    world: Any  # deltaquery.eval.edgar_bench.EdgarWorld
    companies: tuple[str, ...]
    llm: StructuredLLM
    policy: AccessPolicy
    store: EvidenceStore
    contexts: Mapping[int, Mapping[tuple[str, int], str]]
    max_evidence: int = 40
    snapshot: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _naive_cache: dict[str, Any] = field(default_factory=dict)

    @classmethod
    async def create(
        cls,
        *,
        llm: StructuredLLM,
        embedder: Embedder,
        companies: Sequence[str] = DEMO_COMPANIES,
        headers: bool = True,
        max_evidence: int = 40,
        store_path: str = ":memory:",
    ) -> EdgarDemo:
        from deltaquery.eval.edgar_bench import NOCONTEXT_ROOT, EdgarWorld
        from deltaquery.eval.systems import Env

        world = EdgarWorld(NOCONTEXT_ROOT)
        unknown = sorted(set(companies) - set(world.entity_ids))
        if unknown:
            raise ValueError(f"not in the benchmark: {unknown}")
        keep = set(companies)

        def subset(k: int) -> Corpus:
            return Corpus(d for d in world.corpus(k).documents if d.entity in keep)

        env = await Env.create(
            {0: subset(0), 1: subset(1)}, world.scope, None, domain=world.domain, embedder=embedder
        )
        policy = AccessPolicy()
        policy.grant(ANALYST, world.scope)  # INTERN gets no grant: refused
        contexts: dict[int, Mapping[tuple[str, int], str]] = {}
        if headers:
            for k, snap in env.snapshots.items():
                ids = {d.source_id for d in snap.corpus.documents}
                ctx = world.passage_context(k)
                contexts[k] = {key: v for key, v in ctx.items() if key[0] in ids}
        return cls(
            env=env,
            world=world,
            companies=tuple(companies),
            llm=llm,
            policy=policy,
            store=EvidenceStore(store_path),
            contexts=contexts,
            max_evidence=max_evidence,
        )

    # -- Backend protocol ---------------------------------------------------------------

    def resolver(self) -> SpanResolver:
        return MultiResolver(s.passages for s in self.env.snapshots.values())

    def session(self, *, scope: str, principal: str) -> DemoSession:
        aliases = {e: self.world.entity_aliases[e] for e in self.companies}
        generator = FactAnswerGenerator(self.llm, self.resolver(), max_evidence=self.max_evidence)
        executor = Executor(self.store, self.env.operators(), self.policy)
        return DemoSession(
            self,
            IntentCompiler(self.llm, self.companies, domain=self.world.domain, aliases=aliases),
            self.env.snapshots[self.snapshot].planner,
            executor,
            principal=principal,
            generator=generator,
            entity_names={e: a[0] for e, a in aliases.items()},
        )

    # -- comparison ---------------------------------------------------------------------

    async def compare(self, turn: Turn, snapshot: int) -> Comparison:
        from deltaquery.eval.systems import CacheKeyConfig, _registry, run_plan_cached

        plan = turn.plan
        skipped = {t.node_id for t in turn.result.trace if t.status is NodeStatus.SKIPPED}
        full = sum(n.operator in RETRIEVERS and n.id not in skipped for n in plan.nodes)
        dq = sum(
            t.status is NodeStatus.EXECUTED and t.operator in RETRIEVERS for t in turn.result.trace
        )
        out, _, _, naive_ops = await run_plan_cached(
            plan, _registry(self.env.operators()), self._naive_cache, CacheKeyConfig(), self.policy
        )
        revoked = self.policy.revoked_sources(self.world.scope)
        bad = [e for e in out.evidence if e.source_id in revoked]
        return Comparison(
            version=turn.trace.version,
            snapshot=snapshot,
            searches_full=full,
            searches_deltaquery=dq,
            searches_exact_cache=naive_ops,
            exact_cache_revoked_sources=sorted({e.source_id for e in bad}),
            exact_cache_revoked_passages=len(bad),
            exact_cache_same_output=output_key(out.evidence)
            == output_key(turn.result.output.evidence),
        )

    # -- state and admin ----------------------------------------------------------------

    def state(self) -> DemoState:
        revoked = self.policy.revoked_sources(self.world.scope)
        years: dict[str, dict[int, str]] = {}
        for r in self.world.manifest["filings"]:
            years.setdefault(r["ticker"].lower(), {})[int(r["snapshot"])] = str(r["fiscal_year"])
        companies = [
            CompanyState(
                id=e,
                name=self.world.short_name(e),
                fiscal_years=years.get(e, {}),
                sources=[
                    SourceState(
                        source_id=d.source_id,
                        name=section_name(d.source_id),
                        revoked=d.source_id in revoked,
                    )
                    for d in self.env.snapshots[self.snapshot].corpus.documents
                    if d.entity == e
                ],
            )
            for e in self.companies
        ]
        names = [self.world.short_name(e) for e in self.companies]
        names += names[:1] * (3 - len(names))  # examples need three names
        return DemoState(
            scope=self.world.scope,
            snapshot=self.snapshot,
            snapshot_labels={0: "Older 10-K", 1: "Newer 10-K"},
            metrics=list(self.world.domain.topic_names),
            companies=companies,
            principals={
                ANALYST: "can read the filings",
                INTERN: "no access (requests are refused)",
                ADMIN: "runs the admin actions",
            },
            examples=[
                f"Compare {names[0]} and {names[1]} revenue and net income",
                f"Replace {names[1]} with {names[2]}",
                "Also show total assets",
                f"What was {names[-1]}'s cash?",
            ],
        )

    def _source_ids(self) -> set[str]:
        return {d.source_id for s in self.env.snapshots.values() for d in s.corpus.documents}

    async def revoke(self, source_id: str) -> None:
        async with self.lock:
            self.policy.revoke_source(self.world.scope, source_id)

    async def restore(self, source_id: str) -> None:
        async with self.lock:
            self.policy.restore_source(self.world.scope, source_id)

    async def set_snapshot(self, snapshot: int) -> None:
        async with self.lock:
            self.snapshot = snapshot


def create_demo_app(demo: EdgarDemo) -> FastAPI:
    app = create_app(demo)
    owned = app.state.owned
    router = APIRouter(prefix="/demo")

    def admin(principal: str) -> None:
        if principal != ADMIN:
            raise HTTPException(403, "admin actions require the principal 'admin'")

    def known(source_id: str) -> None:
        if not re.fullmatch(r"[a-z0-9.\-]{1,80}", source_id) or source_id not in demo._source_ids():
            raise HTTPException(404, "unknown source")

    @router.get("/state")
    async def state(principal: Principal) -> DemoState:
        return demo.state()

    @router.post("/revoke")
    async def revoke(body: SourceAction, principal: Principal) -> DemoState:
        admin(principal)
        known(body.source_id)
        await demo.revoke(body.source_id)
        return demo.state()

    @router.post("/restore")
    async def restore(body: SourceAction, principal: Principal) -> DemoState:
        admin(principal)
        known(body.source_id)
        await demo.restore(body.source_id)
        return demo.state()

    @router.post("/snapshot")
    async def snapshot(body: SnapshotAction, principal: Principal) -> DemoState:
        admin(principal)
        if body.snapshot not in demo.env.snapshots:
            raise HTTPException(404, "unknown snapshot")
        await demo.set_snapshot(body.snapshot)
        return demo.state()

    @router.get("/sessions/{session_id}/comparisons")
    async def comparisons(session_id: str, principal: Principal) -> list[Comparison]:
        session = owned(session_id, principal).session
        assert isinstance(session, DemoSession)
        return [session.comparisons[v] for v in sorted(session.comparisons)]

    app.include_router(router)
    return app
