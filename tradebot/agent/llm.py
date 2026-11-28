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


# USD per million tokens: (input, output). Cache writes bill at 1.25x input,
# cache reads at 0.1x input. Unknown models are priced like Opus (conservative).
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def usage_cost(model: str, usage) -> float:
    inp, out = PRICES.get(model, PRICES["claude-opus-5-5"])

    def g(k):
        return int(getattr(usage, k, 0) or 0)
    return (g("input_tokens") * inp + g("output_tokens") * out
            + g("cache_creation_input_tokens") * inp * 1.25 + g("cache_read_input_tokens") * inp * 0.1) / 1e6


class TokenBudget:
    """Persistent per-day API spend cap in US dollars (tokens are tracked too).
    Runs stop once the day's budget is spent."""

    def __init__(self, path: Path, daily_limit: float):
        self.path = Path(path)
        self.daily_limit = daily_limit
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get("date") == date.today().isoformat():
                return data
        return {"date": date.today().isoformat(), "usd": 0.0, "tokens": 0, "by_model": {}}

    @property
    def used(self) -> float:
        """Dollars spent today."""
        return float(self._load().get("usd", 0.0))

    def check(self) -> None:
        if self.used >= self.daily_limit:
            raise BudgetExceeded(f"daily API budget ${self.daily_limit:.2f} spent")

    def record(self, model: str, usage) -> None:
        if usage is None:
            return
        data = self._load()
        cost = usage_cost(model, usage)
        n = int(getattr(usage, "input_tokens", 0) or 0) + int(getattr(usage, "output_tokens", 0) or 0)
        data["usd"] = data.get("usd", 0.0) + cost
        data["tokens"] = data.get("tokens", 0) + n
        m = data["by_model"].setdefault(model, {"usd": 0.0, "tokens": 0})
        m["usd"] += cost
        m["tokens"] += n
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
