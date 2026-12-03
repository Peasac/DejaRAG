"""Two-minute demo: what is reused, what is re-run, and what is blocked.

    uv run python examples/demo.py

No network and no LLM: the intents a model would propose are written out by hand, so every
number below is deterministic. Everything after the intent (planning, signatures, reuse,
access checks) is the real runtime.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from deltaquery.compiler.intent import Intent
from deltaquery.compiler.planner import Planner, PlannerConfig
from deltaquery.evidence.access import AccessDenied, AccessPolicy
from deltaquery.evidence.corpus import Corpus, PassageSet
from deltaquery.evidence.store import EvidenceStore
from deltaquery.operators.bm25 import BM25Index, BM25Operator
from deltaquery.operators.coverage import ClaimCheckOperator
from deltaquery.operators.dense import DenseIndex, DenseOperator
from deltaquery.operators.embedding import HashingEmbedder
from deltaquery.operators.fusion import RRFOperator
from deltaquery.operators.merge import MergeOperator
from deltaquery.operators.rerank import LabelRerankOperator
from deltaquery.runtime.executor import ExecutionResult, Executor, NodeStatus

CORPUS = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "corpus.json"
SCOPE = "demo"
USER = "alice"


def intent(*entities: str, topics: tuple[str, ...] = ("disaster_recovery",)) -> Intent:
    return Intent.model_validate(
        {
            "task": "compare" if len(entities) > 1 else "describe",
            "entities": entities,
            "dimensions": topics,
        }
    )


def show(step: int, said: str, r: ExecutionResult) -> None:
    print(f"\n{step}. {said}")
    for t in r.trace:
        mark = {"executed": "RUN  ", "reused": "reuse", "skipped": "skip "}[t.status.value]
        print(f"     {mark}  {t.node_id}")
    ran, kept = len(r.ids_with(NodeStatus.EXECUTED)), len(r.ids_with(NodeStatus.REUSED))
    sources = sorted({e.source_id for e in r.output.evidence})
    print(f"   -> {ran} run, {kept} reused; evidence from: {', '.join(sources)}")


async def main() -> None:
    passages = PassageSet(Corpus.from_json(CORPUS))
    bm25 = BM25Index(passages)
    dense = await DenseIndex.build(passages, HashingEmbedder())
    policy = AccessPolicy()
    policy.grant(USER, SCOPE)
    store = EvidenceStore(":memory:")
    executor = Executor(
        store,
        [
            BM25Operator(bm25),
            DenseOperator(dense),
            RRFOperator(),
            MergeOperator(),
            ClaimCheckOperator(passages),
            LabelRerankOperator(passages),
        ],
        policy,
    )
    planner = Planner(PlannerConfig(bm25=bm25, dense=dense, access_scope=SCOPE))

    async def run(i: Intent, who: str = USER) -> ExecutionResult:
        return await executor.execute(planner.build(i), principal=who)

    show(1, '"Compare AWS and Azure on disaster recovery"', await run(intent("AWS", "Azure")))
    show(2, '"Replace Azure with GCP"  (the AWS work is kept)', await run(intent("AWS", "GCP")))
    show(3, "Asked again, nothing changed", await run(intent("AWS", "GCP")))

    policy.revoke_source(SCOPE, "aws-dr-rpo")
    r = await run(intent("AWS", "GCP"))
    show(4, "Access to 'aws-dr-rpo' is revoked, then asked again", r)
    assert all(e.source_id != "aws-dr-rpo" for e in r.output.evidence)
    print("   -> no evidence from 'aws-dr-rpo'; the GCP retrieval was untouched")

    full = await executor.execute(planner.build(intent("AWS", "GCP")), principal=USER, reuse=False)
    same = full.output.artifact_hash == r.output.artifact_hash
    assert same
    print(f"   -> identical to re-running everything: {same}")

    print("\n5. Someone without access to this scope asks the same question")
    try:
        await run(intent("AWS", "GCP"), who="mallory")
    except AccessDenied as exc:
        print(f"   -> refused before anything was read or reused: {exc}")
    await store.close()


if __name__ == "__main__":
    asyncio.run(main())
