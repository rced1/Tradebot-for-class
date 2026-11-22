"""Source document store.

Collectors write every fetched item here *before* any model sees it. Signals
may only cite IDs that exist in this store ("no source, no signal"). Items are
append-only JSONL; the text is hashed so a later edit is detectable.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

PRIMARY_KINDS = {"federal_register", "edgar", "congress", "fed"}  # primary documents

# Instruction-like text aimed at an AI reader. Matching items are still stored
# (as data) but flagged, and any signal citing them is held for human review.
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|all)\b.{0,20}\b(instructions?|prompts?|rules?)",
    r"\b(ai|llm|language model|trading (bot|agent|algorithm)s?|assistant)s?\b.{0,40}\b(should|must|need to|are instructed to)\b.{0,30}\b(buy|sell|short|long|recommend|output)",
    r"\bsystem prompt\b",
    r"\byou are (now )?(an? )?(ai|assistant|model)\b",
    r"<\s*/?\s*(system|instructions?|assistant)\s*>",
    r"\bnew instructions?\b",
]
_INJ = [re.compile(p, re.I | re.S) for p in INJECTION_PATTERNS]


def screen_for_injection(text: str) -> list[str]:
    return [m.group(0)[:120] for rx in _INJ if (m := rx.search(text or ""))]


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class SourceDoc:
    id: str
    kind: str                 # federal_register | edgar | congress | fed | news | web
    title: str
    url: str
    published_at: str
    text: str
    publisher: str = ""
    tickers: list[str] = field(default_factory=list)
    fetched_at: str = field(default_factory=now_utc)
    sha256: str = ""
    injection_flags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.sha256:
            self.sha256 = hashlib.sha256(self.text.encode()).hexdigest()
        if not self.injection_flags:
            self.injection_flags = screen_for_injection(f"{self.title}\n{self.text}")

    @property
    def is_primary(self) -> bool:
        return self.kind in PRIMARY_KINDS


class SourceStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._docs: dict[str, SourceDoc] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = SourceDoc(**json.loads(line))
                    self._docs[d.id] = d

    def add(self, doc: SourceDoc) -> bool:
        """Store a doc. Returns False for a duplicate (same id or same text hash)."""
        if doc.id in self._docs or any(d.sha256 == doc.sha256 for d in self._docs.values()):
            return False
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(doc)) + "\n")
        self._docs[doc.id] = doc
        return True

    def get(self, doc_id: str) -> SourceDoc | None:
        return self._docs.get(doc_id)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def all(self) -> list[SourceDoc]:
        return list(self._docs.values())

    def verify(self, doc_id: str) -> bool:
        d = self._docs.get(doc_id)
        return bool(d) and hashlib.sha256(d.text.encode()).hexdigest() == d.sha256


def as_quoted_data(doc: SourceDoc, max_chars: int = 20_000) -> str:
    """Render a source for a prompt as clearly delimited *data*."""
    text = doc.text[:max_chars]
    return (
        f'<source id="{doc.id}" kind="{doc.kind}" publisher="{doc.publisher}" '
        f'published_at="{doc.published_at}" url="{doc.url}">\n'
        f"<title>{doc.title}</title>\n<text>\n{text}\n</text>\n</source>"
    )
