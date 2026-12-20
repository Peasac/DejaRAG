"""DejaRAG quickstart: a sync search function, your own access check, a cache file.

    pip install dejarag
    python quickstart.py

Run it twice: the second run finds the results in `quickstart-cache.sqlite3` and sends nothing
to the search engine.
"""

from __future__ import annotations

from collections.abc import Sequence

from dejarag import (
    AccessDenied,
    CallbackPolicy,
    ExternalRetriever,
    Hit,
    IncrementalSearch,
    SearchRequest,
    SearchResult,
)
from dejarag.canonical import sha256_hex

DOCS = {
    "aws-dr": "AWS disaster recovery: cross-region replication, RPO of minutes.",
    "azure-dr": "Azure Site Recovery replicates VMs to a secondary region.",
    "gcp-dr": "GCP disaster recovery uses regional failover and dual-region buckets.",
}
HIDDEN: set[str] = set()  # documents your permission system has withdrawn
engine_calls = 0


def my_search(req: SearchRequest) -> Sequence[Hit]:
    """Stands in for your vector database or search API. It must filter
    `req.exclude_sources` before ranking and be repeatable for a given data version."""
    global engine_calls
    engine_calls += 1
    words = set(req.query.lower().split())
    hits = [
        Hit(
            source_id=d,
            source_version=sha256_hex(t)[:12],
            text=t,
            score=len(words & set(t.lower().split())),
        )
        for d, t in DOCS.items()
        if d not in req.exclude_sources
    ]
    hits = sorted((h for h in hits if h.score > 0), key=lambda h: (-h.score, h.source_id))
    return hits[: req.top_k]


def can_read(user: str, scope: str) -> bool:
    """Your access check. Anything but True (including an exception) means no access."""
    return user in {"alice", "bob"} and scope == "cloud-docs"


policy = CallbackPolicy(can_read=can_read, revoked_sources=lambda scope: HIDDEN)
search = ExternalRetriever("cloud-index", my_search, data_version="index-v1")


def show(label: str, r: SearchResult, sent: int) -> None:
    print(f"{label:<34} engine calls: {sent}, reused: {r.searches_reused}")
    for e in r.evidence:
        print(f"    {e.source_id:<9} {r.text(e)}")


def ask(inc: IncrementalSearch, label: str, queries: Sequence[str], user: str = "alice") -> None:
    before = engine_calls
    r = inc.search_sync(queries, principal=user, scope="cloud-docs", top_k=1)
    show(label, r, engine_calls - before)


with IncrementalSearch([search], policy, store="quickstart-cache.sqlite3") as inc:
    ask(inc, "AWS and Azure", ["aws disaster recovery", "azure disaster recovery"])
    ask(inc, "Swap Azure for GCP", ["aws disaster recovery", "gcp disaster recovery"])
    HIDDEN.add("aws-dr")
    ask(inc, "After 'aws-dr' is withdrawn", ["aws disaster recovery", "gcp disaster recovery"])
    HIDDEN.clear()
    try:
        ask(inc, "Someone without access", ["aws disaster recovery"], user="mallory")
    except AccessDenied as exc:
        print(f"{'Someone without access':<34} refused: {exc}")
