"""DeltaBench-EDGAR: a revision benchmark over real 10-K filings (public-domain SEC data).

World:
- Entities are companies (explicit CIKs; tickers drift). Snapshot 0 = each company's
  second-latest 10-K, snapshot 1 = its latest, under the same source ids, so a new fiscal
  year is a real source update.
- Each filing is split into one source document per 10-K Item (front matter, Item 1, 1A, ...,
  Item 8, ...): a revocation can remove one section while the same figure stays available in
  another (statements vs notes vs MD&A tables).
- One passage per extracted block (paragraph or table row). With `context=True`, a table row
  is prefixed deterministically with company, fiscal year and the nearest preceding heading,
  because rows like "Total net sales | 416,161 | 391,035" carry none of that themselves.
- Gold for (company, metric, snapshot): every block that carries the filer's inline-XBRL tag
  for the metric's company-wide value for that filing's fiscal period, and whose value agrees
  with the SEC company-facts API. A (company, metric) slot is "available" only if gold exists
  in both snapshots.

Topics are the finance `Domain`; there are no constraint attributes yet.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dejarag.compiler.intent import Intent, Task
from dejarag.domain import Domain, TopicSpec
from dejarag.eval.edgar import Edgar, Filing
from dejarag.eval.edgar_probe import METRICS, _api_value, _period_ok
from dejarag.eval.edgar_text import Block, extract_blocks, parse_contexts
from dejarag.eval.synth import Sequence, Step
from dejarag.evidence.corpus import Corpus, SourceDocument, chunk_paragraphs

DATASET_VERSION = "deltabench-edgar-v1"
SCOPE = "edgar"
BUILD_ROOT = Path("data") / "edgar" / "bench-v1"
NOCONTEXT_ROOT = BUILD_ROOT.with_name(BUILD_ROOT.name + "-nocontext")
BENCH_DIR = Path("bench") / DATASET_VERSION

# ticker -> CIK. Chosen for sector spread before looking at any data.
COMPANIES: dict[str, int] = {
    "AAPL": 320193, "MSFT": 789019, "NVDA": 1045810, "AMZN": 1018724, "GOOGL": 1652044,
    "META": 1326801, "ORCL": 1341439, "CSCO": 858877, "INTC": 50863, "ADBE": 796343,
    "JNJ": 200406, "PFE": 78003, "MRK": 310158, "UNH": 731766, "ABBV": 1551152,
    "XOM": 34088, "CVX": 93410, "JPM": 19617, "BAC": 70858, "WFC": 72971,
    "WMT": 104169, "KO": 21344, "PEP": 77476, "PG": 80424, "COST": 909832,
    "HD": 354950, "MCD": 63908, "NKE": 320187, "CAT": 18230, "HON": 773840,
    "T": 732717, "VZ": 732712, "DIS": 1744489, "BA": 12927,
}  # fmt: skip

# How people name the companies in a message (grounding matches only these, never tickers).
# Written by hand, reviewed once; the first alias is used in generated message text.
ALIASES: dict[str, tuple[str, ...]] = {
    "aapl": ("Apple",), "msft": ("Microsoft",), "nvda": ("Nvidia",), "amzn": ("Amazon",),
    "googl": ("Alphabet", "Google"), "meta": ("Meta Platforms", "Meta", "Facebook"),
    "orcl": ("Oracle",), "csco": ("Cisco",), "intc": ("Intel",), "adbe": ("Adobe",),
    "jnj": ("Johnson & Johnson", "J&J"), "pfe": ("Pfizer",), "mrk": ("Merck",),
    "unh": ("UnitedHealth", "United Health"), "abbv": ("AbbVie",),
    "xom": ("ExxonMobil", "Exxon Mobil", "Exxon"), "cvx": ("Chevron",),
    "jpm": ("JPMorgan", "JPMorgan Chase", "JP Morgan"), "bac": ("Bank of America", "BofA"),
    "wfc": ("Wells Fargo",), "wmt": ("Walmart",), "ko": ("Coca-Cola", "Coke"),
    "pep": ("PepsiCo", "Pepsi"), "pg": ("Procter & Gamble", "P&G"), "cost": ("Costco",),
    "hd": ("Home Depot",), "mcd": ("McDonald's", "McDonalds", "McDonald\u2019s"),
    "nke": ("Nike",), "cat": ("Caterpillar",), "hon": ("Honeywell",), "t": ("AT&T",),
    "vz": ("Verizon",), "dis": ("Disney", "Walt Disney"), "ba": ("Boeing",),
}  # fmt: skip

FINANCE = Domain(
    name="finance",
    version="2",  # v2: label patterns for the row-label rerank (Phase 17)
    entity_noun="public companies",
    entity_short="companies",
    topics=(
        TopicSpec(
            "revenue",
            "total revenue revenues net sales",
            (r"\brevenues?\b", r"\bsales\b", r"\btop[\s-]?line\b"),
            label_patterns=(
                r"(?:total\s+)?(?:net\s+)?(?:revenues?|sales)(?:,\s*net)?",
                r"(?:total\s+)?(?:net\s+)?sales\s+and\s+(?:other\s+)?(?:operating\s+)?revenues?",
                r"sales\s+to\s+customers",
            ),
        ),
        TopicSpec(
            "net_income",
            "net income",
            (r"net\s+income", r"\bnet\s+(?:profit|earnings)\b", r"\bbottom[\s-]?line\b"),
            label_patterns=(
                r"net\s+(?:income|earnings)(?:\s*\(loss\))?(?:\s+attributable\s+to\s+.+)?",
            ),
        ),
        TopicSpec(
            "operating_income",
            "operating income",
            (r"operating\s+(?:income|profit)", r"\bebit\b"),
            label_patterns=(r"(?:total\s+)?operating\s+(?:income|profit)(?:\s*\(loss\))?",),
        ),
        TopicSpec(
            "total_assets",
            "total assets",
            (r"\bassets\b",),
            label_patterns=(r"total\s+assets",),
        ),
        TopicSpec(
            "cash",
            "cash and cash equivalents",
            (r"\bcash\b",),
            label_patterns=(
                r"cash\s+and\s+cash\s+equivalents(?:,?\s+(?:at\s+)?end\s+of\s+(?:the\s+)?"
                r"(?:year|period))?",
            ),
        ),
        TopicSpec(
            "rnd_expense",
            "research and development expense",
            (r"\br\s*&\s*d\b", r"research\s+and\s+development"),
            label_patterns=(r"research,?\s+(?:and|&)\s+development(?:\s+expenses?)?",),
        ),
        TopicSpec(
            "long_term_debt",
            "long-term debt",
            (r"long[\s-]+term\s+debt", r"\bdebt\b"),
            label_patterns=(r"(?:total\s+)?long[\s-]+term\s+debt\b.*",),
        ),
        TopicSpec(
            "eps_diluted",
            "diluted earnings per share",
            (r"\beps\b", r"per\s+share"),
            label_patterns=(
                r"diluted(?:\s+(?:net\s+)?(?:earnings|income)\s+per\s+(?:common\s+)?share.*)?",
                r"(?:net\s+)?(?:earnings|income)\s+per\s+(?:common\s+)?share\W*diluted.*",
            ),
        ),
    ),
    attributes=(),
)

assert set(FINANCE.topic_names) == set(METRICS)

_ITEM = re.compile(r"^item\s+(\d{1,2})([a-c])?\s*(?:[.:|\-\u2013\u2014]|$)", re.I)
_TOC_TAIL = re.compile(r"^(?:page\s*)?\d{1,3}$|^\([a-z]\)$", re.I)


def _item_rank(num: int, letter: str | None) -> tuple[int, str]:
    return (num, (letter or "").lower())


def section_of(blocks: list[Block]) -> list[str]:
    """Section label per block: 'front', then 'item1', 'item1a', ... A heading is a short block
    (prose or a layout-table row) starting "Item N"; table-of-contents rows (ending in a page
    number) are ignored, and only increasing item numbers count, so cross-references do not
    split."""
    out: list[str] = []
    cur, rank = "front", (-1, "")
    for b in blocks:
        last_cell = b.text.rsplit("|", 1)[-1].strip()
        toc_row = b.in_table and "|" in b.text and bool(_TOC_TAIL.match(last_cell))
        if len(b.text.split()) <= 20 and not toc_row:
            m = _ITEM.match(b.text)
            if m:
                r = _item_rank(int(m.group(1)), m.group(2))
                if r > rank:
                    rank = r
                    cur = f"item{r[0]}{r[1]}"
        out.append(cur)
    return out


def _heading(b: Block) -> bool:
    words = len(b.text.split())
    return not b.in_table and 0 < words <= 15 and not b.text.endswith(".")


def passage_texts(blocks: list[Block], company: str, fy: str, context: bool) -> list[str]:
    out: list[str] = []
    heading = ""
    for b in blocks:
        if _heading(b):
            heading = b.text
        if context and b.in_table:
            pre = f"{company} 10-K FY{fy}" + (f" | {heading}" if heading else "")
            out.append(f"{pre}: {b.text}")
        else:
            out.append(b.text)
    return out


_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def table_headers(blocks: list[Block]) -> list[str | None]:
    """For each table row: the nearest earlier row of the same table that names at least one
    year and has no tagged facts (a column-header row), else None."""
    out: list[str | None] = []
    current: dict[int, str] = {}
    for b in blocks:
        if b.table is None or not b.in_table:
            out.append(None)
            continue
        out.append(current.get(b.table))
        if not b.facts and _YEAR.search(b.text):
            current[b.table] = b.text
    return out


@dataclass(frozen=True)
class FilingRecord:
    ticker: str
    name: str
    cik: int
    snapshot: int
    accession: str
    report_date: str
    fiscal_year: str


def _fy(report_date: str) -> str:
    return report_date[:4]


def build_filing(
    ticker: str,
    name: str,
    snapshot: int,
    f: Filing,
    html: str,
    facts: dict[str, Any],
    context: bool,
) -> tuple[
    list[SourceDocument],
    dict[str, list[list[Any]]],
    dict[str, list[str]],
    dict[str, dict[str, str]],
]:
    """Source documents (one per section) and gold {metric: [[source_id, passage index]]}."""
    blocks = extract_blocks(html)
    contexts = parse_contexts(html)
    sections = section_of(blocks)
    texts = passage_texts(blocks, name, _fy(f.report_date), context)
    by_section: dict[str, list[int]] = {}
    for i, s in enumerate(sections):
        by_section.setdefault(s, []).append(i)
    docs: list[SourceDocument] = []
    where: dict[int, tuple[str, int]] = {}
    headers = table_headers(blocks)
    head_by_doc: dict[str, dict[str, str]] = {}
    for s, idxs in by_section.items():
        sid = f"{ticker.lower()}-10k-{s}"
        docs.append(
            SourceDocument(
                source_id=sid,
                entity=ticker.lower(),
                title=f"{name} 10-K FY{_fy(f.report_date)} {s}",
                text="\n\n".join(texts[i] for i in idxs),
                access_scope=SCOPE,
            )
        )
        for j, i in enumerate(idxs):
            where[i] = (sid, j)
            h = headers[i]
            if h is not None:
                head_by_doc.setdefault(sid, {})[str(j)] = h
    gold: dict[str, list[list[Any]]] = {}
    shown: dict[str, list[str]] = {}  # the figure as the filing displays it, for answer grading
    for metric, concepts in METRICS.items():
        api = _api_value(facts, concepts, f)
        if api is None:
            continue
        names = {f"us-gaap:{c}" for c in concepts}
        hits = sorted(
            {
                where[i]
                for i, b in enumerate(blocks)
                for tf in b.facts
                if tf.concept in names
                and tf.context in contexts
                and _period_ok(metric, contexts[tf.context], f.report_date)
                and tf.value is not None
                and abs(tf.value - api) <= max(1.0, abs(api) * 1e-6)
            }
        )
        if hits:
            gold[metric] = [list(h) for h in hits]
            shown[metric] = sorted(
                {
                    tf.text
                    for b in blocks
                    for tf in b.facts
                    if tf.concept in names
                    and tf.context in contexts
                    and _period_ok(metric, contexts[tf.context], f.report_date)
                    and tf.value is not None
                    and abs(tf.value - api) <= max(1.0, abs(api) * 1e-6)
                }
            )
    return docs, gold, shown, head_by_doc


async def build(root: Path = BUILD_ROOT, context: bool = True) -> dict[str, Any]:
    """Fetch (cached) and write corpus_v0/v1.json, gold.json, filings.json, manifest.json."""
    e = Edgar()
    corpora: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    gold: dict[str, dict[str, dict[str, list[list[Any]]]]] = {"0": {}, "1": {}}
    values: dict[str, dict[str, dict[str, list[str]]]] = {"0": {}, "1": {}}
    heads: dict[str, dict[str, dict[str, str]]] = {"0": {}, "1": {}}
    records: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for ticker, cik in COMPANIES.items():
        sub = await e.submissions(cik)
        name = str(sub.get("name", ticker))
        reports = (await e.annual_reports(cik, need=2))[:2]
        if len(reports) < 2:
            skipped[ticker] = f"{len(reports)} annual reports found"
            continue
        facts = await e.company_facts(cik)
        filings = {0: reports[1], 1: reports[0]}
        built = {}
        for snap, f in filings.items():
            html = (await e.document(f)).decode("utf-8", errors="replace")
            built[snap] = build_filing(ticker, name, snap, f, html, facts, context)
        if not built[0][1] or not built[1][1]:
            skipped[ticker] = "no tagged gold in one snapshot (financials not in primary doc?)"
            continue
        for snap, f in filings.items():
            docs, g, shown, hd = built[snap]
            heads[str(snap)].update(hd)
            values[str(snap)][ticker.lower()] = shown
            corpora[snap] += [d.model_dump(mode="json") for d in docs]
            gold[str(snap)][ticker.lower()] = g
            records.append(
                FilingRecord(
                    ticker, name, cik, snap, f.accession, f.report_date, _fy(f.report_date)
                ).__dict__
            )
        print(f"{ticker}: {len(built[0][0])}/{len(built[1][0])} sections, "
              f"metrics {sorted(set(built[0][1]) & set(built[1][1]))}", flush=True)  # fmt: skip
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "corpus_v0.json": corpora[0],
        "corpus_v1.json": corpora[1],
        "gold.json": gold,
        "values.json": values,
        "headers.json": heads,
        "filings.json": records,
    }
    for fname, obj in files.items():
        (root / fname).write_text(json.dumps(obj), encoding="utf-8")
    manifest = {
        "dataset": DATASET_VERSION,
        "context_prefix": context,
        "companies": sorted({r["ticker"] for r in records}),
        "skipped": skipped,
        "filings": records,
        "sha256": {
            fname: hashlib.sha256((root / fname).read_bytes()).hexdigest() for fname in files
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


class EdgarWorld:
    """Loaded benchmark world; the runner's interface (see eval/runner.py `Bench`)."""

    domain = FINANCE
    scope = SCOPE
    dataset = DATASET_VERSION

    def __init__(self, root: Path = BUILD_ROOT) -> None:
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.gold = json.loads((root / "gold.json").read_text(encoding="utf-8"))
        vpath = root / "values.json"
        self.values = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {}
        hpath = root / "headers.json"
        self.headers = json.loads(hpath.read_text(encoding="utf-8")) if hpath.exists() else {}
        self._corpus: dict[int, Corpus] = {}
        self.names = {
            r["ticker"].lower(): r["name"] for r in self.manifest["filings"] if r["snapshot"] == 1
        }
        self.entity_ids = sorted(self.names)
        self.entity_aliases: dict[str, tuple[str, ...]] | None = {
            e: ALIASES[e] for e in self.entity_ids
        }
        self.available: dict[str, list[str]] = {
            e: sorted(set(self.gold["0"].get(e, {})) & set(self.gold["1"].get(e, {})))
            for e in self.entity_ids
        }

    @property
    def meta(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "manifest_sha256": self.manifest["sha256"]}

    def name_of(self, entity_id: str) -> str:
        return self.names[entity_id]

    def short_name(self, entity_id: str) -> str:
        return ALIASES[entity_id][0]

    def passage_context(self, snapshot: int) -> dict[tuple[str, int], str]:
        """(source_id, span start) -> the table's column-header row, for table rows that have
        one. For display to the answer model only; never indexed."""
        out: dict[tuple[str, int], str] = {}
        for doc in self.corpus(snapshot).documents:
            heads = self.headers.get(str(snapshot), {}).get(doc.source_id)
            if not heads:
                continue
            passages = chunk_paragraphs(doc)
            for idx, text in heads.items():
                out[(doc.source_id, passages[int(idx)].span.start)] = text
        return out

    def fact_values(self, snapshot: int, intent: Intent) -> dict[tuple[str, str], list[str]]:
        """Gold figures as displayed in the filing, per (company, metric) slot."""
        snap = self.values.get(str(snapshot), {})
        return {
            (e, m): list(snap.get(e, {}).get(m, []))
            for e in intent.entities
            for m in intent.dimensions
        }

    def fact_patterns(self, snapshot: int, intent: Intent) -> list[re.Pattern[str]]:
        """One pattern per (company, metric) slot: the figure as displayed in the filing,
        commas optional (e.g. 416,161 or 416161). Strict: '$416.2 billion' does not count."""
        pats: list[re.Pattern[str]] = []
        for e in intent.entities:
            for m in intent.dimensions:
                shown = self.values.get(str(snapshot), {}).get(e, {}).get(m, [])
                alts = sorted({_number_regex(x) for x in shown if _number_regex(x)})
                if alts:
                    pats.append(re.compile(r"(?<![\d.,])(?:" + "|".join(alts) + r")(?![\d])"))
        return pats

    def corpus(self, snapshot: int) -> Corpus:
        if snapshot not in self._corpus:
            raw = json.loads((self.root / f"corpus_v{snapshot}.json").read_text(encoding="utf-8"))
            self._corpus[snapshot] = Corpus(SourceDocument.model_validate(d) for d in raw)
        return self._corpus[snapshot]

    def gold_slots(
        self, snapshot: int, corpus: Corpus, intent: Intent, revoked: frozenset[str]
    ) -> list[set[tuple[str, int, int]]]:
        """One set of acceptable passages per (company, metric) slot; any one is a hit."""
        docs = {d.source_id: d for d in corpus.documents}
        spans: dict[str, list[tuple[int, int]]] = {}
        slots: list[set[tuple[str, int, int]]] = []
        for e in intent.entities:
            for m in intent.dimensions:
                slot: set[tuple[str, int, int]] = set()
                for sid, idx in self.gold[str(snapshot)].get(e, {}).get(m, []):
                    if sid in revoked:
                        continue
                    if sid not in spans:
                        spans[sid] = [
                            (p.span.start, p.span.end) for p in chunk_paragraphs(docs[sid])
                        ]
                    s, t = spans[sid][idx]
                    slot.add((sid, s, t))
                slots.append(slot)
        return slots

    def gold_sources(self, snapshot: int, entity: str, metric: str) -> list[str]:
        return sorted({sid for sid, _ in self.gold[str(snapshot)].get(entity, {}).get(metric, [])})


def _number_regex(shown: str) -> str:
    digits = shown.replace("$", "").strip()
    if not re.fullmatch(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?", digits):
        return ""
    whole, _, frac = digits.partition(".")
    groups = whole.split(",")
    body = groups[0] + "".join(",?" + g for g in groups[1:])
    return body + (r"\." + frac if frac else "")


# -- sequences ------------------------------------------------------------------------------


def _intent(entities: list[str], dims: list[str]) -> Intent:
    return Intent.model_validate(
        {
            "task": Task.COMPARE if len(entities) > 1 else Task.DESCRIBE,
            "entities": entities,
            "dimensions": dims,
        },
        context={"domain": FINANCE},
    )


def _label(metric: str) -> str:
    return metric.replace("_", " ").replace("rnd", "R&D").replace("eps", "EPS")


def generate_sequences(world: EdgarWorld, n: int = 200, seed: int = 11) -> list[Sequence]:
    rng = random.Random(seed)
    ents = world.entity_ids
    pools = {"dev": ents[0::2], "test": ents[1::2]}
    out: list[Sequence] = []

    def ok(es: list[str], dims: list[str]) -> bool:
        return all(d in world.available[e] for e in es for d in dims)

    def fresh(pool: list[str], exclude: frozenset[str] = frozenset()) -> Intent:
        for _ in range(1000):
            es = rng.sample([e for e in pool if e not in exclude], 2)
            common = sorted(set(world.available[es[0]]) & set(world.available[es[1]]))
            if common:
                return _intent(es, [rng.choice(common)])
        raise RuntimeError("no company pair shares a metric")

    def ask(it: Intent) -> str:
        names = " and ".join(world.short_name(e) for e in it.entities)
        return f"Compare {names} on {', '.join(_label(d) for d in it.dimensions)}"

    for i in range(n):
        split = "dev" if i % 2 == 0 else "test"
        pool = pools[split]
        cur = fresh(pool)
        steps = [Step(kind="new", text=ask(cur), intent=cur.model_dump(mode="json"))]
        snapshot_used = revoke_used = False
        snapshot = 0
        length = rng.choice([4, 5, 6])
        tries = 0
        while len(steps) < length and tries < 100:
            tries += 1
            es, dims = list(cur.entities), list(cur.dimensions)
            options = ["replace_entity", "add_dimension", "repeat", "unrelated"]
            if len(es) < 4:
                options.append("add_entity")
            if len(es) > 2:
                options.append("remove_entity")
            if len(dims) > 1:
                options.append("remove_dimension")
            if not snapshot_used:
                options += ["source_update"] * 2
            if not revoke_used:
                options += ["revoke_source"] * 2
            kind = rng.choice(options)
            event: dict[str, Any] | None = None
            if kind == "replace_entity":
                old = rng.choice(es)
                cands = [e for e in pool if e not in es and ok([e], dims)]
                if not cands:
                    continue
                new = rng.choice(cands)
                es = [new if e == old else e for e in es]
                text = f"Replace {world.short_name(old)} with {world.short_name(new)}"
            elif kind == "add_entity":
                cands = [e for e in pool if e not in es and ok([e], dims)]
                if not cands:
                    continue
                new = rng.choice(cands)
                es.append(new)
                text = f"Also include {world.short_name(new)}"
            elif kind == "remove_entity":
                old = rng.choice(es)
                es.remove(old)
                text = f"Drop {world.short_name(old)}"
            elif kind == "add_dimension":
                cands = [d for d in FINANCE.topic_names if d not in dims and ok(es, [d])]
                if not cands:
                    continue
                d = rng.choice(cands)
                dims.append(d)
                text = f"Also compare {_label(d)}"
            elif kind == "remove_dimension":
                d = rng.choice(dims)
                dims.remove(d)
                text = f"Ignore {_label(d)} now"
            elif kind == "repeat":
                text = "Show that again"
            elif kind == "unrelated":
                cur = fresh(pool, exclude=frozenset(es))
                steps.append(Step(kind=kind, text=ask(cur), intent=cur.model_dump(mode="json")))
                continue
            elif kind == "source_update":
                snapshot_used = True
                snapshot = 1
                event = {"snapshot": 1}
                text = "Check again with the latest filings"
            else:  # revoke one section that holds gold for the current question
                cands = sorted(
                    {sid for e in es for d in dims for sid in world.gold_sources(snapshot, e, d)}
                )
                if not cands:
                    continue
                revoke_used = True
                event = {"revoke": rng.choice(cands)}
                text = "Check again with the latest filings"
            cur = _intent(es, dims)
            steps.append(
                Step(kind=kind, text=text, intent=cur.model_dump(mode="json"), event=event)
            )
        out.append(Sequence(id=f"{split}-{i:04d}", split=split, steps=tuple(steps)))
    return out


def offtarget_variant(world: EdgarWorld, seqs: list[Sequence], seed: int = 31) -> list[Sequence]:
    """The same sequences, except each revocation withdraws a section of the same company that
    holds no gold for the question at that point (a random one, seeded per sequence id).

    Every other step is unchanged, so results pair turn by turn with the original. Such a
    revocation cannot remove an answer, but it does change BM25 collection statistics for that
    company's steps, which is where "rerun only if a revoked source is in the result" can give
    a result that differs from a fresh search."""
    in_both = {d.source_id for d in world.corpus(0).documents} & {
        d.source_id for d in world.corpus(1).documents
    }
    sections: dict[str, list[str]] = {}
    for sid in in_both:
        sections.setdefault(sid.split("-10k-")[0], []).append(sid)
    out = []
    for q in seqs:
        rng = random.Random(f"{seed}:{q.id}")
        snapshot = 0
        steps = []
        for st in q.steps:
            ev = st.event or {}
            if "snapshot" in ev:
                snapshot = int(ev["snapshot"])
            if "revoke" in ev:
                it = st.intent
                gold = {
                    sid
                    for e in it["entities"]
                    for m in it["dimensions"]
                    for sid in world.gold_sources(snapshot, e, m)
                }
                company = str(ev["revoke"]).split("-10k-")[0]
                cands = sorted(set(sections[company]) - gold)
                st = st.model_copy(update={"event": {**ev, "revoke": rng.choice(cands)}})
            steps.append(st)
        out.append(q.model_copy(update={"steps": tuple(steps)}))
    return out
