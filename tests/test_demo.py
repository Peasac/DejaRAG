"""SEC demo backend on the fixture corpus: admin actions, refusals and the exact-cache comparison.

The comparison is display-only; these tests check it reports what an exact cache that ignores
permissions would have done, and that DeltaQuery's own output is unaffected by it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any, ClassVar

import pytest
from conftest import CORPUS_PATH, SCOPE
from fastapi.testclient import TestClient

from deltaquery.demo.edgar import ADMIN, ANALYST, INTERN, EdgarDemo, create_demo_app
from deltaquery.domain import DEFAULT_DOMAIN
from deltaquery.eval.systems import Env
from deltaquery.evidence.access import AccessPolicy
from deltaquery.evidence.corpus import Corpus, SourceDocument
from deltaquery.evidence.store import EvidenceStore

INTENT = {"task": "compare", "entities": ["aws", "azure"], "dimensions": ["disaster_recovery"]}
H = {
    ANALYST: {"X-Principal": ANALYST},
    ADMIN: {"X-Principal": ADMIN},
    INTERN: {"X-Principal": INTERN},
}


class FakeLLM:
    model_version = "fake/demo@0"

    async def complete_json(self, *, schema: dict[str, Any], **_: Any) -> dict[str, Any]:
        if "facts" in json.dumps(schema):
            return {"facts": []}  # abstains; answers are not what these tests check
        return dict(INTENT)


class FakeWorld:
    scope = SCOPE
    domain = DEFAULT_DOMAIN
    entity_aliases: ClassVar[dict[str, tuple[str, ...]]] = {
        "aws": ("AWS",),
        "azure": ("Azure",),
        "gcp": ("GCP",),
    }
    manifest: ClassVar[dict[str, Any]] = {
        "filings": [
            {"ticker": t, "snapshot": k, "fiscal_year": str(2025 + k)}
            for t in ("AWS", "AZURE", "GCP")
            for k in (0, 1)
        ]
    }

    def short_name(self, e: str) -> str:
        return self.entity_aliases[e][0]


@pytest.fixture
def demo() -> Iterator[tuple[TestClient, EdgarDemo]]:
    c0 = Corpus.from_json(CORPUS_PATH)
    c1 = Corpus(
        d
        if d.source_id != "azure-backup"
        else SourceDocument(**{**d.model_dump(), "text": d.text + " Updated this year."})
        for d in c0.documents
    )
    env = asyncio.run(Env.create({0: c0, 1: c1}, SCOPE, None))
    policy = AccessPolicy()
    policy.grant(ANALYST, SCOPE)
    d = EdgarDemo(
        env=env,
        world=FakeWorld(),
        companies=("aws", "azure", "gcp"),
        llm=FakeLLM(),
        policy=policy,
        store=EvidenceStore(":memory:"),
        contexts={},
    )
    with TestClient(create_demo_app(d)) as client:
        yield client, d


def _ask(client: TestClient, sid: str) -> dict[str, Any]:
    r = client.post(
        f"/sessions/{sid}/queries",
        json={"text": "Compare AWS and Azure disaster recovery"},
        headers=H[ANALYST],
    )
    assert r.status_code == 200, r.text
    return dict(r.json())


def _evidence_sources(client: TestClient, sid: str, version: int) -> set[str]:
    plan = client.get(f"/sessions/{sid}/plans/{version}", headers=H[ANALYST]).json()
    out = next(n for n in plan["nodes"] if n["id"] == plan["output_id"])
    return {e["source_id"] for e in out["evidence"]}


def test_revocation_switch_and_comparison(demo: tuple[TestClient, EdgarDemo]) -> None:
    client, _ = demo
    sid = client.post("/sessions", json={"scope": SCOPE}, headers=H[ANALYST]).json()["session_id"]

    _ask(client, sid)
    assert "aws-dr-rpo" in _evidence_sources(client, sid, 1)
    _ask(client, sid)  # unchanged: everything reused, by both
    (c1, c2) = client.get(f"/demo/sessions/{sid}/comparisons", headers=H[ANALYST]).json()
    assert c1["searches_deltaquery"] == c1["searches_full"] == c1["searches_exact_cache"] > 0
    assert c2["searches_deltaquery"] == c2["searches_exact_cache"] == 0
    assert c1["exact_cache_same_output"] and c2["exact_cache_same_output"]

    # Only the admin may revoke.
    body = {"source_id": "aws-dr-rpo"}
    assert client.post("/demo/revoke", json=body, headers=H[ANALYST]).status_code == 403
    assert (
        client.post("/demo/revoke", json={"source_id": "nope"}, headers=H[ADMIN]).status_code == 404
    )
    st = client.post("/demo/revoke", json=body, headers=H[ADMIN]).json()
    aws = next(c for c in st["companies"] if c["id"] == "aws")
    assert next(s for s in aws["sources"] if s["source_id"] == "aws-dr-rpo")["revoked"]

    _ask(client, sid)
    assert "aws-dr-rpo" not in _evidence_sources(client, sid, 3)
    c3 = client.get(f"/demo/sessions/{sid}/comparisons", headers=H[ANALYST]).json()[2]
    assert 0 < c3["searches_deltaquery"] < c3["searches_full"]  # only AWS work reruns
    assert c3["searches_exact_cache"] == 0
    assert c3["exact_cache_revoked_sources"] == ["aws-dr-rpo"]
    assert not c3["exact_cache_same_output"]

    # Newer filing: every search reruns (the snapshot is in every signature).
    assert (
        client.post("/demo/snapshot", json={"snapshot": 1}, headers=H[ADMIN]).json()["snapshot"]
        == 1
    )
    _ask(client, sid)
    c4 = client.get(f"/demo/sessions/{sid}/comparisons", headers=H[ANALYST]).json()[3]
    assert c4["snapshot"] == 1
    assert c4["searches_deltaquery"] == c4["searches_full"] == c4["searches_exact_cache"]
    assert "aws-dr-rpo" not in _evidence_sources(client, sid, 4)

    # Restoring access lets the earlier (pre-revocation) artifacts be valid again.
    client.post("/demo/restore", json=body, headers=H[ADMIN])
    client.post("/demo/snapshot", json={"snapshot": 0}, headers=H[ADMIN])
    _ask(client, sid)
    c5 = client.get(f"/demo/sessions/{sid}/comparisons", headers=H[ANALYST]).json()[4]
    assert c5["searches_deltaquery"] == 0
    assert "aws-dr-rpo" in _evidence_sources(client, sid, 5)


def test_refusals(demo: tuple[TestClient, EdgarDemo]) -> None:
    client, _ = demo
    assert client.post("/sessions", json={"scope": SCOPE}, headers=H[INTERN]).status_code == 403
    sid = client.post("/sessions", json={"scope": SCOPE}, headers=H[ANALYST]).json()["session_id"]
    # Another principal cannot see the session's comparisons (same 404 as a missing session).
    assert client.get(f"/demo/sessions/{sid}/comparisons", headers=H[ADMIN]).status_code == 404
    assert client.post("/demo/snapshot", json={"snapshot": 7}, headers=H[ADMIN]).status_code == 404


def test_state_lists_sections_and_examples(demo: tuple[TestClient, EdgarDemo]) -> None:
    client, _ = demo
    st = client.get("/demo/state", headers=H[ANALYST]).json()
    assert st["snapshot"] == 0 and [c["id"] for c in st["companies"]] == ["aws", "azure", "gcp"]
    assert st["companies"][0]["fiscal_years"] == {"0": "2025", "1": "2026"}
    assert len(st["examples"]) == 4
