"""Collectors pull new public items, dedupe and timestamp them. No LLM here."""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from html.parser import HTMLParser

from ..sources import SourceDoc

log = logging.getLogger(__name__)
DEFAULT_UA = "tradebot-research/0.1"


def http_get(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 30) -> bytes:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params, doseq=True)}"
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    return json.loads(http_get(url, params, headers))


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    return "\n".join(p.parts)


def parse_rss(xml_bytes: bytes) -> list[dict]:
    """Minimal RSS 2.0 / Atom parser -> [{title, link, published, summary, id}]."""
    root = ET.fromstring(xml_bytes)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    items = []
    for it in root.iter("item"):
        items.append({"title": it.findtext("title", ""), "link": it.findtext("link", ""),
                      "published": it.findtext("pubDate", ""), "summary": it.findtext("description", ""),
                      "id": it.findtext("guid", "") or it.findtext("link", "")})
    for e in root.findall("a:entry", ns):
        link = e.find("a:link", ns)
        items.append({"title": e.findtext("a:title", "", ns), "link": link.get("href") if link is not None else "",
                      "published": e.findtext("a:updated", "", ns), "summary": e.findtext("a:summary", "", ns),
                      "id": e.findtext("a:id", "", ns)})
    return items


class Collector(ABC):
    name: str = "base"

    @abstractmethod
    def fetch(self) -> list[SourceDoc]:
        """Return new items. Must not raise on network errors - log and return []."""

    def safe_fetch(self) -> list[SourceDoc]:
        try:
            return self.fetch()
        except Exception as e:  # one bad feed must not stop the sweep
            log.warning("collector %s failed: %s", self.name, e)
            return []
