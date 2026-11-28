"""Sleeve A - multi-speed trend (core, 40% of risk, Phase 1).

EWMA crossovers 16/64, 32/128, 64/256 plus breakout rules, each vol-scaled
and capped, then averaged with a forecast diversification multiplier.
"""
from __future__ import annotations

import pandas as pd

from .base import FORECAST_CAP, Sleeve, scale_and_cap

EWMAC_PAIRS = ((16, 64), (32, 128), (64, 256))
BREAKOUT_WINDOWS = (40, 80, 160)
FDM = 1.25  # rough diversification multiplier for ~6 correlated rules


def ewmac(prices: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    """Crossover divided by daily price-unit volatility (so it is unit-free)."""
    diff = prices.ewm(span=fast, min_periods=fast).mean() - prices.ewm(span=slow, min_periods=slow).mean()
    price_vol = prices.diff().ewm(span=35, min_periods=10).std()
    return diff / price_vol


def breakout(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Where price sits in its recent range: -1 at the low, +1 at the high,
    smoothed so it doesn't flip daily."""
    hi = prices.rolling(window, min_periods=window // 2).max()
    lo = prices.rolling(window, min_periods=window // 2).min()
    mid = (hi + lo) / 2
    raw = (prices - mid) / (hi - lo)
    return raw.ewm(span=max(window // 4, 2)).mean()


class TrendSleeve(Sleeve):
    name = "trend"

    def __init__(self, pairs=EWMAC_PAIRS, breakouts=BREAKOUT_WINDOWS, fdm: float = FDM):
        self.pairs = pairs
        self.breakouts = breakouts
        self.fdm = fdm

    def forecasts(self, prices: pd.DataFrame, **_) -> pd.DataFrame:
        rules = [scale_and_cap(ewmac(prices, f, s)) for f, s in self.pairs]
        rules += [scale_and_cap(breakout(prices, w)) for w in self.breakouts]
        combined = sum(r.fillna(0) for r in rules) / len(rules)
        return (combined * self.fdm).clip(-FORECAST_CAP, FORECAST_CAP)
