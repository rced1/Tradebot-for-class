"""Signal JSON schema + validator.

Two layers:
  1. JSON-schema check (types, enums, ranges) - `SIGNAL_SCHEMA`.
  2. Semantic checks the schema can't express: every cited source exists in
     the store, single-stock theses have 2+ independent sources or 1 primary
     document, entry windows are ordered, sources flagged for prompt
     injection force a human hold, liquidity filter.

`THESIS_API_SCHEMA` is the subset Claude fills in (we add ids, timestamps and
model/prompt versions ourselves), simplified for structured outputs.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import jsonschema

from .sources import SourceStore

EVENT_TYPES = ["trade_policy", "legislation", "regulation", "fda", "antitrust", "monetary_macro",
               "corporate_filing", "insider_activity", "activist", "buyback", "general_news", "other"]
CERTAINTY = ["rumored", "proposed", "final", "enacted"]
ACTIONS = ["long", "short", "defined_risk_long", "defined_risk_short"]
RISK_FLAGS = ["binary_regulatory_event", "investigation", "adverse_ruling", "binary_clinical_event",
              "earnings_binary", "litigation", "other"]

_ISO = {"type": "string"}

_THESIS_PROPS = {
    "event": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": EVENT_TYPES},
            "summary": {"type": "string"},
            "certainty": {"type": "string", "enum": CERTAINTY},
            "source_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "event_time": _ISO,
            "effective_date": {"type": ["string", "null"]},
            "reversibility": {"type": "string"},
        },
        "required": ["type", "summary", "certainty", "source_ids", "event_time", "effective_date", "reversibility"],
        "additionalProperties": False,
    },
    "claims": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"text": {"type": "string"},
                           "source_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
            "required": ["text", "source_ids"],
            "additionalProperties": False,
        },
    },
    "causal_chain": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "from": {"type": "string"}, "to": {"type": "string"},
                "direction": {"type": "string", "enum": ["+", "-"]},
                "order": {"type": "integer", "minimum": 1, "maximum": 3},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["from", "to", "direction", "order", "confidence"],
            "additionalProperties": False,
        },
    },
    "positions": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "action": {"type": "string", "enum": ACTIONS},
                "conviction": {"type": "number", "minimum": 0, "maximum": 1},
                "expected_excess_return_bps": {"type": "number"},
                "horizon_days": {"type": "integer", "minimum": 1, "maximum": 60},
                "sector_etf": {"type": "string"},
                "entry_window": {
                    "type": "object",
                    "properties": {"start": _ISO, "end": _ISO},
                    "required": ["start", "end"], "additionalProperties": False,
                },
                "invalidate_if": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "catalyst_dates": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["symbol", "action", "conviction", "expected_excess_return_bps", "horizon_days",
                         "sector_etf", "entry_window", "invalidate_if", "catalyst_dates"],
            "additionalProperties": False,
        },
    },
    "priced_in": {
        "type": "object",
        "properties": {
            "move_since_event_vs_sector_pct": {"type": ["number", "null"]},
            "assessment": {"type": "string", "enum": ["not", "partially", "fully", "unknown"]},
        },
        "required": ["move_since_event_vs_sector_pct", "assessment"],
        "additionalProperties": False,
    },
    "base_rate_note": {"type": "string"},
    "counterarguments": {"type": "array", "items": {"type": "string"}},
    "risk_flags": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}, "flag": {"type": "string", "enum": RISK_FLAGS},
                           "until": {"type": "string"}, "source_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["symbol", "flag", "until", "source_ids"],
            "additionalProperties": False,
        },
    },
}
_THESIS_REQUIRED = list(_THESIS_PROPS)

SIGNAL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "signal_id": {"type": "string", "pattern": r"^sig_\d{4}-\d{2}-\d{2}_\w+$"},
        "created_at": _ISO,
        "model": {"type": "string"},
        "prompt_version": {"type": "string"},
        "redteam": {"type": ["object", "null"]},
        "review_hold": {"type": "boolean"},
        **_THESIS_PROPS,
    },
    "required": ["signal_id", "created_at", "model", "prompt_version", *_THESIS_REQUIRED],
    "additionalProperties": False,
}

_UNSUPPORTED_FOR_API = {"minimum", "maximum", "minItems", "maxItems", "pattern", "format", "$schema"}


def _strip(node):
    if isinstance(node, dict):
        return {k: _strip(v) for k, v in node.items() if k not in _UNSUPPORTED_FOR_API}
    if isinstance(node, list):
        return [_strip(v) for v in node]
    return node


THESIS_API_SCHEMA = _strip({
    "type": "object",
    "properties": copy.deepcopy(_THESIS_PROPS),
    "required": _THESIS_REQUIRED,
    "additionalProperties": False,
})


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    hold_for_review: bool = False
    hold_reasons: list[str] = field(default_factory=list)


def _parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _cited_ids(sig: dict) -> set[str]:
    ids = set(sig["event"]["source_ids"])
    for c in sig.get("claims", []):
        ids.update(c["source_ids"])
    for rf in sig.get("risk_flags", []):
        ids.update(rf.get("source_ids", []))
    return ids


def validate_signal(sig: dict, store: SourceStore,
                    is_liquid: Callable[[str], bool] | None = None) -> ValidationResult:
    errors: list[str] = []
    v = jsonschema.Draft202012Validator(SIGNAL_SCHEMA)
    for e in sorted(v.iter_errors(sig), key=lambda e: list(e.path)):
        errors.append(f"schema: {'/'.join(map(str, e.path))}: {e.message}")
    if errors:
        return ValidationResult(False, errors)

    # No source, no signal.
    cited = _cited_ids(sig)
    unknown = sorted(i for i in cited if i not in store)
    if unknown:
        errors.append(f"unknown source ids: {unknown}")
    tampered = sorted(i for i in cited if i in store and not store.verify(i))
    if tampered:
        errors.append(f"source hash mismatch: {tampered}")
    if sig["positions"] and not sig["claims"]:
        errors.append("positions present but no sourced claims")

    # Single-stock theses: >=2 independent sources, or 1 primary document.
    docs = [store.get(i) for i in cited if i in store]
    primaries = [d for d in docs if d.is_primary]
    def _publisher(d) -> str:
        if d.publisher:
            return d.publisher.lower()
        return d.url.split("/")[2].lower() if "://" in d.url else d.id
    publishers = {_publisher(d) for d in docs}
    if sig["positions"] and not primaries and len(publishers) < 2:
        errors.append("single-stock thesis needs 2 independent sources or 1 primary document")

    for i, p in enumerate(sig["positions"]):
        try:
            if _parse_ts(p["entry_window"]["end"]) <= _parse_ts(p["entry_window"]["start"]):
                errors.append(f"positions/{i}: entry_window end must be after start")
        except ValueError as e:
            errors.append(f"positions/{i}: bad timestamp ({e})")
        if is_liquid is not None and not is_liquid(p["symbol"]):
            errors.append(f"positions/{i}: {p['symbol']} fails liquidity filter")
    try:
        _parse_ts(sig["created_at"]); _parse_ts(sig["event"]["event_time"])
    except ValueError as e:
        errors.append(f"bad timestamp: {e}")

    hold_reasons = [f"source {d.id} flagged for injection: {d.injection_flags}" for d in docs if d.injection_flags]
    return ValidationResult(not errors, errors, bool(hold_reasons), hold_reasons)
