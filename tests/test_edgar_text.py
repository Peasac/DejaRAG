# ruff: noqa: E501  (inline-XBRL fixture lines)
"""10-K inline-XBRL text extraction, on a small hand-written fixture (no network)."""

from __future__ import annotations

import pytest

from deltaquery.eval.edgar import EdgarError, Filing, user_agent
from deltaquery.eval.edgar_probe import probe_filing
from deltaquery.eval.edgar_text import extract_blocks, parse_contexts

HTML = """<html><body>
<div style="display:none"><ix:header><ix:resources>
<xbrli:context id="FY23"><xbrli:entity>x</xbrli:entity><xbrli:period>
<xbrli:startDate>2022-10-01</xbrli:startDate><xbrli:endDate>2023-09-30</xbrli:endDate>
</xbrli:period></xbrli:context>
<xbrli:context id="FY23_seg"><xbrli:entity>x<xbrli:segment><xbrldi:explicitMember>a</xbrldi:explicitMember></xbrli:segment></xbrli:entity><xbrli:period>
<xbrli:startDate>2022-10-01</xbrli:startDate><xbrli:endDate>2023-09-30</xbrli:endDate>
</xbrli:period></xbrli:context>
<xbrli:context id="I23"><xbrli:entity>x</xbrli:entity><xbrli:period><xbrli:instant>2023-09-30</xbrli:instant></xbrli:period></xbrli:context>
</ix:resources></ix:header></div>
<p>Total net sales were $<ix:nonFraction name="us-gaap:Revenues" contextRef="FY23" scale="6" decimals="-6">383,285</ix:nonFraction> million.</p>
<p style="display:none">hidden <ix:nonFraction name="us-gaap:Revenues" contextRef="FY23" scale="6">1</ix:nonFraction></p>
<table><tr><td>Net loss</td><td>$</td><td>(<ix:nonFraction name="us-gaap:NetIncomeLoss" contextRef="FY23" scale="3" sign="-">1,200</ix:nonFraction>)</td></tr>
<tr><td>Segment revenue</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="FY23_seg" scale="6">10</ix:nonFraction></td></tr>
<tr><td>Total assets</td><td><ix:nonFraction name="us-gaap:Assets" contextRef="I23" scale="6">352,583</ix:nonFraction></td></tr></table>
<script>ignored()</script>
</body></html>"""

FILING = Filing(1, "10-K", "0000000001-23-000001", "2023-11-03", "2023-09-30", "a.htm")
FACTS = {
    "facts": {
        "us-gaap": {
            "Revenues": {"units": {"USD": [
                {"accn": FILING.accession, "start": "2022-10-01", "end": "2023-09-30", "val": 383285000000}
            ]}},
            "Assets": {"units": {"USD": [
                {"accn": FILING.accession, "end": "2023-09-30", "val": 352583000000}
            ]}},
        }
    }
}  # fmt: skip


def test_blocks_keep_tagged_facts_and_skip_hidden() -> None:
    blocks = extract_blocks(HTML)
    texts = [b.text for b in blocks]
    assert "Total net sales were $383,285 million." in texts
    assert not any("hidden" in t or "ignored" in t for t in texts)
    row = next(b for b in blocks if b.text.startswith("Net loss"))
    assert row.in_table and row.text == "Net loss | (1,200)"
    (fact,) = row.facts
    assert fact.concept == "us-gaap:NetIncomeLoss" and fact.value == -1_200_000
    prose = next(b for b in blocks if b.text.startswith("Total net sales"))
    assert not prose.in_table and prose.facts[0].value == 383_285_000_000


def test_contexts_exclude_dimensional_ones() -> None:
    c = parse_contexts(HTML)
    assert c == {"FY23": ("2022-10-01", "2023-09-30"), "I23": (None, "2023-09-30")}


def test_probe_matches_company_wide_values_to_the_api() -> None:
    out, _ = probe_filing(HTML, FILING, FACTS)
    assert out["revenue"]["agrees"] and out["revenue"]["in_prose"]
    assert out["revenue"]["text_values"] == [383_285_000_000]  # segment fact excluded
    assert out["total_assets"]["agrees"] and out["total_assets"]["in_table"]
    assert out["net_income"]["tagged_blocks"] == 1 and out["net_income"]["api_value"] is None


def test_user_agent_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(EdgarError):
        user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "no-email-here")
    with pytest.raises(EdgarError):
        user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "DeltaQuery research a@b.org")
    assert user_agent() == "DeltaQuery research a@b.org"
