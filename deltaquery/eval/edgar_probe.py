"""Feasibility probe for an EDGAR revision benchmark (run before building it).

For each company's two most recent 10-Ks and each metric: is the company-wide, full-period
value tagged in the filing text (inline XBRL), in a table and/or in prose, and does it agree
with the SEC company-facts API for the same accession? Prints a summary and writes a JSON
report. Requires SEC_USER_AGENT (see edgar.py).
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from deltaquery.eval.edgar import Edgar, Filing
from deltaquery.eval.edgar_text import Block, extract_blocks, parse_contexts

PROBE_TICKERS = ("AAPL", "MSFT", "JNJ", "XOM", "JPM", "WMT", "KO", "NVDA")
# metric -> candidate us-gaap concepts (filers pick different tags for the same idea)
METRICS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenuesNetOfInterestExpense",
    ),
    "net_income": ("NetIncomeLoss",),
    "operating_income": ("OperatingIncomeLoss",),
    "total_assets": ("Assets",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "rnd_expense": ("ResearchAndDevelopmentExpense",),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "eps_diluted": ("EarningsPerShareDiluted",),
}
INSTANT = {"total_assets", "cash", "long_term_debt"}


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _period_ok(metric: str, period: tuple[str | None, str], report_date: str) -> bool:
    start, end = period
    if end != report_date:
        return False
    if metric in INSTANT:
        return start is None
    return start is not None and 350 <= _days(start, end) <= 380


def _api_value(facts: dict[str, Any], concepts: tuple[str, ...], f: Filing) -> float | None:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for c in concepts:
        for unit_rows in gaap.get(c, {}).get("units", {}).values():
            for r in unit_rows:
                if r.get("accn") == f.accession and r.get("end") == f.report_date:
                    if "start" in r and not 350 <= _days(r["start"], r["end"]) <= 380:
                        continue
                    return float(r["val"])
    return None


def probe_filing(html: str, f: Filing, facts: dict[str, Any]) -> tuple[dict[str, Any], list[Block]]:
    blocks = extract_blocks(html)
    contexts = parse_contexts(html)
    out: dict[str, Any] = {}
    for metric, concepts in METRICS.items():
        names = {f"us-gaap:{c}" for c in concepts}
        hits = [
            (b, tf)
            for b in blocks
            for tf in b.facts
            if tf.concept in names
            and tf.context in contexts
            and _period_ok(metric, contexts[tf.context], f.report_date)
        ]
        api = _api_value(facts, concepts, f)
        vals = {round(tf.value, 2) for _, tf in hits if tf.value is not None}
        out[metric] = {
            "tagged_blocks": len({id(b) for b, _ in hits}),
            "in_table": any(b.in_table for b, _ in hits),
            "in_prose": any(not b.in_table for b, _ in hits),
            "api_value": api,
            "text_values": sorted(vals),
            "agrees": api is not None
            and any(abs(v - api) <= max(1.0, abs(api) * 1e-6) for v in vals),
        }
    return out, blocks


async def run_probe(out_path: Path, tickers: tuple[str, ...] = PROBE_TICKERS) -> dict[str, Any]:
    e = Edgar()
    ciks = await e.tickers()
    report: dict[str, Any] = {"filings": []}
    for t in tickers:
        cik = ciks[t]
        facts = await e.company_facts(cik)
        for f in (await e.annual_reports(cik))[:2]:
            html = (await e.document(f)).decode("utf-8", errors="replace")
            metrics, blocks = probe_filing(html, f, facts)
            report["filings"].append(
                {
                    "ticker": t,
                    "accession": f.accession,
                    "report_date": f.report_date,
                    "html_bytes": len(html),
                    "blocks": len(blocks),
                    "table_blocks": sum(b.in_table for b in blocks),
                    "text_words": sum(len(b.text.split()) for b in blocks),
                    "metrics": metrics,
                }
            )
            print(f"{t} {f.report_date}: {len(blocks)} blocks", flush=True)
    found = Counter()
    agrees = Counter()
    prose = Counter()
    api = Counter()
    for fl in report["filings"]:
        for m, r in fl["metrics"].items():
            api[m] += r["api_value"] is not None
            found[m] += r["tagged_blocks"] > 0
            agrees[m] += r["agrees"]
            prose[m] += r["in_prose"]
    n = len(report["filings"])
    report["summary"] = {
        m: {"filings": n, "api": api[m], "tagged": found[m], "agrees": agrees[m], "prose": prose[m]}
        for m in METRICS
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
