"""DeltaQuery as a layer on top of an existing search engine (no network, no LLM).

    uv run python examples/byo_retriever.py

`my_search` stands in for whatever your RAG app already calls: a vector database, Elasticsearch,
a hosted search API. DeltaQuery decides which of your queries actually need to reach it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from deltaquery.canonical import sha256_hex
from deltaquery.evidence.access import AccessDenied, AccessPolicy
from deltaquery.incremental import IncrementalSearch, SearchResult
from deltaquery.operators.external import ExternalRetriever, Hit, SearchRequest

DOCS = {
    "aws-dr": "AWS disaster recovery: cross-region replication, RPO of minutes.",
    "aws-pricing": "AWS backup storage pricing per GB-month.",
    "azure-dr": "Azure Site Recovery replicates VMs to a secondary region.",
    "gcp-dr": "GCP disaster recovery uses regional failover and dual-region buckets.",
}
calls: list[str] = []


async def my_search(req: SearchRequest) -> Sequence[Hit]:
    """Your existing search. Contract: deterministic, and never return excluded sources."""
    calls.append(req.query)
    words = set(req.query.lower().split())
    hits = [
        Hit(
            source_id=d,
            source_version=sha256_hex(t)[:12],  # changes whenever the text does
            text=t,
            score=len(words & set(t.lower().split())),
        )
        for d, t in DOCS.items()
        if d not in req.exclude_sources
    ]
    hits = [h for h in hits if h.score > 0]
    return sorted(hits, key=lambda h: (-h.score, h.source_id))[: req.top_k]


def show(step: str, r: SearchResult) -> None:
    print(f"{step:<52} -> {r.searches_run} sent to the engine, {r.searches_reused} reused")
    for e in r.evidence:
        print(f"      {e.source_id:<12} {r.text(e)}")


async def main() -> None:
    policy = AccessPolicy()
    policy.grant("alice", "docs")
    search = ExternalRetriever("my-index", my_search, data_version="index-2026-12-01")
    inc = IncrementalSearch([search], policy)

    async def ask(step: str, queries: list[str], who: str = "alice") -> None:
        show(step, await inc.search(queries, principal=who, scope="docs", top_k=2))

    await ask(
        "1. AWS and Azure disaster recovery", ["aws disaster recovery", "azure disaster recovery"]
    )
    await ask("2. Swap Azure for GCP", ["aws disaster recovery", "gcp disaster recovery"])
    await ask("3. Same queries again", ["aws disaster recovery", "gcp disaster recovery"])

    policy.revoke_source("docs", "aws-dr")
    await ask(
        "4. 'aws-dr' revoked, asked again", ["aws disaster recovery", "gcp disaster recovery"]
    )
    print("      (no domain given, so a revocation reruns every step: coarse but safe)")

    DOCS["gcp-dr"] += " Now with turbo replication."
    search.data_version = "index-2026-12-08"  # you reindexed: say so
    await ask("5. Index rebuilt, asked again", ["aws disaster recovery", "gcp disaster recovery"])

    try:
        await ask("6. Someone without access", ["aws disaster recovery"], who="mallory")
    except AccessDenied as exc:
        print(f"{'6. Someone without access':<52} -> refused before any search ({exc})")

    print(f"\nYour engine was called {len(calls)} times for 11 queries.")
    await inc.close()


if __name__ == "__main__":
    asyncio.run(main())
