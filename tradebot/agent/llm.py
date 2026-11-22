"""Thin wrapper around the Anthropic SDK: daily token budget, refusal
handling, server-side refusal fallbacks for Opus/Sonnet, and JSON extraction.

The wrapper takes an injectable `client` so tests run without network or an
API key.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side `fallbacks` parameter.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}


class BudgetExceeded(RuntimeError):
    pass


class ModelRefused(RuntimeError):
    pass


class TokenBudget:
    """Persistent per-day token counter. Runs stop once the budget is spent."""

    def __init__(self, path: Path, daily_limit: int):
        self.path = Path(path)
        self.daily_limit = daily_limit
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get("date") == date.today().isoformat():
                return data
        return {"date": date.today().isoformat(), "used": 0, "by_model": {}}

    @property
    def used(self) -> int:
        return self._load()["used"]

    def check(self) -> None:
        if self.used >= self.daily_limit:
            raise BudgetExceeded(f"daily token budget {self.daily_limit:,} spent")

    def record(self, model: str, usage) -> None:
        data = self._load()
        n = int(getattr(usage, "input_tokens", 0) or 0) + int(getattr(usage, "output_tokens", 0) or 0)
        n += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        data["used"] += n
        data["by_model"][model] = data["by_model"].get(model, 0) + n
        self.path.write_text(json.dumps(data))


@dataclass
class ClaudeClient:
    budget: TokenBudget
    client: object | None = None  # anthropic.Anthropic or a test double

    def __post_init__(self):
        if self.client is None:
            import anthropic  # imported lazily so the engine runs without it
            self.client = anthropic.Anthropic()

    def create(self, *, model: str, effort: str | None = None, **kwargs):
        """messages.create with budget accounting. Opus/Sonnet calls go through
        the beta endpoint with server-side refusal fallbacks enabled."""
        self.budget.check()
        if effort:
            kwargs.setdefault("output_config", {})["effort"] = effort
        if model in _FALLBACK_MODELS:
            resp = self.client.beta.messages.create(
                model=model, betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(model=model, **kwargs)
        self.budget.record(model, getattr(resp, "usage", None))
        if getattr(resp, "stop_reason", None) == "refusal":
            details = getattr(resp, "stop_details", None)
            raise ModelRefused(f"{model} refused: {getattr(details, 'category', None)}")
        return resp


def first_text(resp) -> str:
    for b in resp.content:
        if getattr(b, "type", None) == "text":
            return b.text
    raise ValueError("response has no text block")


def json_output(resp) -> dict:
    """With output_config.format the final text block is valid JSON."""
    if getattr(resp, "stop_reason", None) == "max_tokens":
        raise ValueError("response truncated at max_tokens")
    return json.loads(first_text(resp))


def json_format(schema: dict) -> dict:
    return {"format": {"type": "json_schema", "schema": schema}}
