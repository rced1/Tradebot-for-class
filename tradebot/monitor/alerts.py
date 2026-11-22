"""Alerts and approvals via Telegram or Slack webhooks, plus daily
reconciliation. Secrets come from environment variables (load them from a
secrets manager in production), never from code or config files."""
from __future__ import annotations

import json
import logging
import os
import urllib.request

import pandas as pd

log = logging.getLogger(__name__)


def _post(url: str, payload: dict) -> None:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()


def alert(text: str) -> None:
    """Send to every configured channel; always log."""
    log.warning("ALERT: %s", text)
    try:
        if (hook := os.environ.get("SLACK_WEBHOOK_URL")):
            _post(hook, {"text": text})
        tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
        if tok and chat:
            _post(f"https://api.telegram.org/bot{tok}/sendMessage", {"chat_id": chat, "text": text})
    except Exception as e:  # alerts must never crash the trading loop
        log.error("alert delivery failed: %s", e)


def reconcile(expected: dict[str, float], broker_positions: dict[str, float], tol: float = 1e-6) -> list[str]:
    """Compare the engine's book with the broker's. Any difference is an alert."""
    diffs = []
    for s in sorted(set(expected) | set(broker_positions)):
        e, b = expected.get(s, 0.0), broker_positions.get(s, 0.0)
        if abs(e - b) > tol * max(1.0, abs(e)):
            diffs.append(f"{s}: engine {e:g} vs broker {b:g}")
    return diffs


def fill_slippage_report(fills: pd.DataFrame) -> pd.DataFrame:
    """fills: columns symbol, qty, price, ref_price. Gate before Phase 4:
    paper fills and slippage must match the backtest cost model."""
    f = fills.copy()
    f["slippage_bps"] = (f["price"] / f["ref_price"] - 1) * 1e4 * f["qty"].apply(lambda q: 1 if q > 0 else -1)
    return f.groupby("symbol")["slippage_bps"].agg(["mean", "count"])
