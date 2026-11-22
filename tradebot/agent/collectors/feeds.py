"""Concrete collectors for the public sources in the design doc.

  Federal Register API  - executive orders, proposed/final rules (no key)
  SEC EDGAR             - 8-K / Form 4 / SC 13D current filings feed (needs a
                          descriptive User-Agent with contact info, per SEC policy)
  Congress.gov API      - bill actions (needs a free api.data.gov key)
  Federal Reserve       - press release RSS (FOMC statements etc.)
  Alpaca news           - general/wire news (needs Alpaca keys; read-only data API)
  JSONL drop folder     - manual items, and the offline/demo path
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, timedelta
from pathlib import Path

from ..sources import SourceDoc
from .base import Collector, html_to_text, http_get, http_json, parse_rss


class FederalRegisterCollector(Collector):
    name = "federal_register"
    URL = "https://www.federalregister.gov/api/v1/documents.json"

    def __init__(self, days_back: int = 1, types=("RULE", "PRORULE", "PRESDOCU", "NOTICE"), per_page: int = 100):
        self.days_back, self.types, self.per_page = days_back, types, per_page

    def fetch(self) -> list[SourceDoc]:
        params = {
            "per_page": self.per_page, "order": "newest",
            "conditions[publication_date][gte]": (date.today() - timedelta(days=self.days_back)).isoformat(),
            "conditions[type][]": list(self.types),
            "fields[]": ["document_number", "title", "abstract", "html_url", "publication_date", "type",
                         "agencies", "action", "effective_on"],
        }
        data = http_json(self.URL, params)
        out = []
        for r in data.get("results", []):
            agencies = ", ".join(a.get("name", "") for a in r.get("agencies", []) if a)
            text = (f"Type: {r.get('type')}\nAction: {r.get('action')}\nAgencies: {agencies}\n"
                    f"Effective: {r.get('effective_on')}\n\n{r.get('abstract') or ''}")
            out.append(SourceDoc(id=f"fr_{r['document_number']}", kind="federal_register", title=r["title"],
                                 url=r["html_url"], published_at=f"{r['publication_date']}T00:00:00Z",
                                 text=text, publisher="Federal Register"))
        return out


class EdgarCollector(Collector):
    """Latest filings of the given forms from EDGAR's current-events Atom feed."""
    name = "edgar"
    URL = "https://www.sec.gov/cgi-bin/browse-edgar"

    def __init__(self, user_agent: str, forms=("8-K", "4", "SC 13D"), count: int = 100):
        self.user_agent, self.forms, self.count = user_agent, forms, count

    def fetch(self) -> list[SourceDoc]:
        out = []
        for form in self.forms:
            xml = http_get(self.URL, {"action": "getcurrent", "type": form, "count": self.count, "output": "atom"},
                           headers={"User-Agent": self.user_agent})
            for it in parse_rss(xml):
                acc = it["id"].split("accession-number=")[-1] if "accession-number=" in it["id"] else \
                    hashlib.sha1(it["id"].encode()).hexdigest()[:16]
                out.append(SourceDoc(id=f"edgar_{acc}", kind="edgar", title=it["title"], url=it["link"],
                                     published_at=it["published"], text=html_to_text(it["summary"]) or it["title"],
                                     publisher="SEC EDGAR"))
        return out


class CongressCollector(Collector):
    name = "congress"
    URL = "https://api.congress.gov/v3/bill"

    def __init__(self, api_key: str | None = None, limit: int = 100):
        self.api_key = api_key or os.environ.get("CONGRESS_API_KEY")
        self.limit = limit

    def fetch(self) -> list[SourceDoc]:
        if not self.api_key:
            return []
        data = http_json(self.URL, {"api_key": self.api_key, "limit": self.limit, "sort": "updateDate+desc",
                                    "format": "json"})
        out = []
        for b in data.get("bills", []):
            la = b.get("latestAction") or {}
            bid = f"{b.get('congress')}-{b.get('type')}{b.get('number')}-{la.get('actionDate')}"
            out.append(SourceDoc(id=f"congress_{bid}", kind="congress", title=b.get("title", ""),
                                 url=b.get("url", "").split("?")[0],
                                 published_at=f"{la.get('actionDate', '')}T00:00:00Z",
                                 text=f"Latest action ({la.get('actionDate')}): {la.get('text')}",
                                 publisher="Congress.gov"))
        return out


class FedPressCollector(Collector):
    name = "fed"
    URL = "https://www.federalreserve.gov/feeds/press_all.xml"

    def fetch(self) -> list[SourceDoc]:
        out = []
        for it in parse_rss(http_get(self.URL)):
            h = hashlib.sha1(it["link"].encode()).hexdigest()[:16]
            out.append(SourceDoc(id=f"fed_{h}", kind="fed", title=it["title"], url=it["link"],
                                 published_at=it["published"], text=html_to_text(it["summary"]) or it["title"],
                                 publisher="Federal Reserve"))
        return out


class AlpacaNewsCollector(Collector):
    """Benzinga wire via Alpaca's market-data news endpoint (read-only data keys)."""
    name = "news"
    URL = "https://data.alpaca.markets/v1beta1/news"

    def __init__(self, limit: int = 50):
        # Same keys as the paper account; separate data keys still work.
        self.key = os.environ.get("ALPACA_DATA_KEY_ID") or os.environ.get("ALPACA_API_KEY_ID")
        self.secret = os.environ.get("ALPACA_DATA_SECRET_KEY") or os.environ.get("ALPACA_API_SECRET_KEY")
        self.limit = limit

    def fetch(self) -> list[SourceDoc]:
        if not (self.key and self.secret):
            return []
        data = http_json(self.URL, {"limit": self.limit, "include_content": "true"},
                         headers={"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret})
        out = []
        for n in data.get("news", []):
            out.append(SourceDoc(id=f"news_{n['id']}", kind="news", title=n.get("headline", ""), url=n.get("url", ""),
                                 published_at=n.get("created_at", ""), publisher=n.get("source", "news"),
                                 text=html_to_text(n.get("content") or "") or n.get("summary", ""),
                                 tickers=n.get("symbols", [])))
        return out


class JsonlDropCollector(Collector):
    """Reads *.jsonl files (one SourceDoc dict per line) from a folder, then
    moves them to processed/. Useful for manual items and offline demos."""
    name = "drop"

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def fetch(self) -> list[SourceDoc]:
        out = []
        if not self.folder.exists():
            return out
        done = self.folder / "processed"
        for f in sorted(self.folder.glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.append(SourceDoc(**json.loads(line)))
            done.mkdir(exist_ok=True)
            f.replace(done / f.name)
        return out


def default_collectors(edgar_user_agent: str, drop_folder: Path) -> list[Collector]:
    return [FederalRegisterCollector(), EdgarCollector(edgar_user_agent), CongressCollector(),
            FedPressCollector(), AlpacaNewsCollector(), JsonlDropCollector(drop_folder)]
