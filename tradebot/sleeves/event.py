"""Sleeve G - Claude event sleeve. 0% risk until the promotion gates pass,
then 25% of its target, scaling toward a 10% cap.

Reads *accepted* signals from the ledger only. Each position is active from
its entry-window start for `horizon_days` business days, or until an
invalidation is recorded. Caps (<= 5 open theses, <= 5% per stock, defined
risk for binary events) are enforced again by the risk layer.
"""
from __future__ import annotations

import pandas as pd

from tradebot.agent.ledger import SignalLedger, naive

from .base import FORECAST_CAP, Sleeve

MAX_OPEN_THESES = 5


class EventSleeve(Sleeve):
    name = "event"

    def __init__(self, ledger: SignalLedger, min_conviction: float = 0.55):
        self.ledger = ledger
        self.min_conviction = min_conviction

    def invalidated(self) -> set[tuple[str, str]]:
        return {(r["payload"]["signal_id"], r["payload"]["symbol"]) for r in self.ledger.records("invalidation")}

    def forecasts(self, prices: pd.DataFrame, **_) -> pd.DataFrame:
        out = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        open_count = pd.Series(0, index=prices.index)
        dead = self.invalidated()
        signals = sorted(self.ledger.signals(), key=lambda s: s["created_at"])
        for sig in signals:
            for p in sig["positions"]:
                if p["symbol"] not in out.columns or p["conviction"] < self.min_conviction:
                    continue
                if (sig["signal_id"], p["symbol"]) in dead:
                    continue
                start = max(naive(p["entry_window"]["start"]), naive(sig["created_at"])).normalize()
                end = start + pd.offsets.BDay(p["horizon_days"])
                window = (out.index > start) & (out.index <= end)  # trade the day after
                window &= (open_count < MAX_OPEN_THESES).values
                sign = 1 if p["action"] in ("long", "defined_risk_long") else -1
                # conviction 0.5 -> 0, 1.0 -> cap
                fc = sign * (p["conviction"] - 0.5) * 2 * FORECAST_CAP
                out.loc[window, p["symbol"]] += fc
                open_count[window] += 1
        return out.clip(-FORECAST_CAP, FORECAST_CAP)
