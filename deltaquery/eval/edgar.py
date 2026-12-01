"""SEC EDGAR fetcher (public-domain US government data), cached on disk.

SEC fair-access policy: every request must declare a contact in the User-Agent, and clients
must stay under 10 requests/second. The contact is read from the SEC_USER_AGENT environment
variable (e.g. "DeltaQuery research you@example.com") and is never written to disk or logs.
Nothing is fetched without it.

Cache layout under `root` (default data/edgar, gitignored):
  company_tickers.json
  submissions/CIK##########.json
  companyfacts/CIK##########.json
  filings/<cik>/<accession>/<primary document>
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEC_WWW = "https://www.sec.gov"
SEC_DATA = "https://data.sec.gov"
MIN_INTERVAL_S = 0.2  # 5 requests/second, half the SEC limit
_UA_RE = re.compile(r"^\S.*\s\S+@\S+\.\S+$")


class EdgarError(RuntimeError):
    pass


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not _UA_RE.match(ua):
        raise EdgarError(
            "set SEC_USER_AGENT to '<project name> <contact email>' before fetching from SEC"
        )
    return ua


@dataclass(frozen=True)
class Filing:
    cik: int
    form: str
    accession: str  # with dashes, e.g. 0000320193-23-000106
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        acc = self.accession.replace("-", "")
        return f"{SEC_WWW}/Archives/edgar/data/{self.cik}/{acc}/{self.primary_document}"


class Edgar:
    def __init__(self, root: Path = Path("data") / "edgar", timeout_s: float = 30.0) -> None:
        self.root = root
        self.timeout_s = timeout_s
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def _get(self, url: str, dest: Path) -> bytes:
        if dest.exists():
            return dest.read_bytes()
        ua = user_agent()
        async with self._lock:  # serialize + space requests
            wait = self._last + MIN_INTERVAL_S - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()
            body = await asyncio.to_thread(self._fetch, url, ua)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(body)
        tmp.replace(dest)
        return body

    def _fetch(self, url: str, ua: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "identity"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data: bytes = resp.read()
                return data
        except (urllib.error.URLError, TimeoutError) as exc:
            raise EdgarError(f"GET {url} failed: {exc}") from exc

    async def _json(self, url: str, dest: Path) -> Any:
        return json.loads(await self._get(url, dest))

    async def tickers(self) -> dict[str, int]:
        raw = await self._json(
            f"{SEC_WWW}/files/company_tickers.json", self.root / "company_tickers.json"
        )
        return {str(v["ticker"]).upper(): int(v["cik_str"]) for v in raw.values()}

    async def submissions(self, cik: int) -> dict[str, Any]:
        name = f"CIK{cik:010d}.json"
        out: dict[str, Any] = await self._json(
            f"{SEC_DATA}/submissions/{name}", self.root / "submissions" / name
        )
        return out

    async def company_facts(self, cik: int) -> dict[str, Any]:
        name = f"CIK{cik:010d}.json"
        out: dict[str, Any] = await self._json(
            f"{SEC_DATA}/api/xbrl/companyfacts/{name}", self.root / "companyfacts" / name
        )
        return out

    async def annual_reports(self, cik: int, form: str = "10-K", need: int = 2) -> list[Filing]:
        """Original annual reports (not amendments), newest first. Reads the recent-filings
        index, then older paged index files until `need` reports are found (heavy filers'
        recent index can cover only weeks)."""
        sub = await self.submissions(cik)

        def collect(idx: dict[str, Any]) -> list[Filing]:
            return [
                Filing(
                    cik=cik,
                    form=idx["form"][i],
                    accession=idx["accessionNumber"][i],
                    filing_date=idx["filingDate"][i],
                    report_date=idx["reportDate"][i],
                    primary_document=idx["primaryDocument"][i],
                )
                for i in range(len(idx["form"]))
                if idx["form"][i] == form and idx["primaryDocument"][i]
            ]

        out = collect(sub["filings"]["recent"])
        for page in sub["filings"].get("files", []):
            if len(out) >= need:
                break
            name = str(page["name"])
            if not re.fullmatch(r"CIK\d{10}-submissions-\d{3}\.json", name):
                raise EdgarError(f"unexpected submissions page name {name!r}")
            out += collect(
                await self._json(f"{SEC_DATA}/submissions/{name}", self.root / "submissions" / name)
            )
        return sorted(out, key=lambda f: f.filing_date, reverse=True)

    async def document(self, f: Filing) -> bytes:
        acc = f.accession.replace("-", "")
        return await self._get(f.url, self.root / "filings" / str(f.cik) / acc / f.primary_document)
