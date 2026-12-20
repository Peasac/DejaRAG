"""DejaRAG in front of a real vector database (Chroma), with real embeddings.

    pip install dejarag chromadb "tokenizers<1"
    python chroma_example.py

The first run downloads Chroma's default embedding model (all-MiniLM-L6-v2, about 80 MB).
(`tokenizers<1`: chromadb 1.5.9's default embedding fails with tokenizers 1.0.)

Step 4 reruns every search, including ones that never returned the withdrawn document: for a
black-box search DejaRAG cannot tell which searches a revocation could affect, so it reruns all
of them in that scope. Correct, but coarse.
No LangChain needed: the search function below calls Chroma directly.
"""

from __future__ import annotations

from collections.abc import Sequence

import chromadb

from dejarag import AccessPolicy, ExternalRetriever, Hit, IncrementalSearch, SearchRequest

DOCS = {
    "aws-dr": "AWS disaster recovery: cross-region replication with an RPO of minutes.",
    "aws-pricing": "AWS backup storage is priced per GB-month, with cheaper cold tiers.",
    "azure-dr": "Azure Site Recovery replicates virtual machines to a secondary region.",
    "azure-pricing": "Azure Backup charges per protected instance plus storage used.",
    "gcp-dr": "Google Cloud disaster recovery uses regional failover and dual-region buckets.",
    "gcp-pricing": "Google Cloud backup pricing depends on storage class and retrieval.",
}

client = chromadb.EphemeralClient()  # chromadb.PersistentClient(path=...) in a real app
collection = client.get_or_create_collection("cloud-docs")
collection.upsert(
    ids=list(DOCS),
    documents=list(DOCS.values()),
    metadatas=[{"source": d, "scope": "cloud-docs"} for d in DOCS],
)
chroma_calls = 0


def chroma_search(req: SearchRequest) -> Sequence[Hit]:
    """Removed documents are excluded inside Chroma's query (the `where` filter), so Chroma
    ranks only what the user may see. Chroma returns distances (lower is better): negate."""
    global chroma_calls
    chroma_calls += 1
    conditions: list[dict[str, object]] = [{"scope": req.access_scope}]
    if req.exclude_sources:
        conditions.append({"source": {"$nin": sorted(req.exclude_sources)}})
    where = conditions[0] if len(conditions) == 1 else {"$and": conditions}
    res = collection.query(query_texts=[req.query], n_results=req.top_k, where=where)
    return [
        Hit(source_id=meta["source"], source_version="v1", text=doc, score=-dist)
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        )
    ]


policy = AccessPolicy()
policy.grant("alice", "cloud-docs")
# Bump data_version whenever you add, edit or delete documents in the collection.
search = ExternalRetriever("chroma", chroma_search, data_version="2026-12-21")


def ask(inc: IncrementalSearch, label: str, queries: list[str]) -> None:
    before = chroma_calls
    r = inc.search_sync(queries, principal="alice", scope="cloud-docs", top_k=2)
    print(f"{label:<38} Chroma queries: {chroma_calls - before}, reused: {r.searches_reused}")
    for q, ev in r.per_query.items():
        print(f"    {q!r:<34} -> {', '.join(e.source_id for e in ev)}")


with IncrementalSearch([search], policy) as inc:
    ask(
        inc,
        "1. AWS vs Azure disaster recovery",
        ["AWS disaster recovery", "Azure disaster recovery"],
    )
    ask(inc, "2. Swap Azure for Google Cloud", ["AWS disaster recovery", "GCP disaster recovery"])
    ask(
        inc,
        "3. Add pricing for both",
        [
            "AWS disaster recovery",
            "GCP disaster recovery",
            "AWS backup pricing",
            "GCP backup pricing",
        ],
    )
    policy.revoke_source("cloud-docs", "aws-dr")
    ask(
        inc,
        "4. 'aws-dr' withdrawn, asked again",
        [
            "AWS disaster recovery",
            "GCP disaster recovery",
            "AWS backup pricing",
            "GCP backup pricing",
        ],
    )
