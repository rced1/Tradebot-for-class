"""Price data: loaders, a synthetic generator for offline research/tests, and
the volatility estimator every sleeve shares.

Prices are wide DataFrames: DatetimeIndex (business days) x symbol columns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 256


def load_csv_prices(path: str | Path) -> pd.DataFrame:
    """Load a wide CSV (first column = date, remaining = close per symbol)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return df.astype(float)


def synthetic_prices(
    symbols: list[str],
    n_days: int = 2000,
    seed: int = 7,
    annual_vol: float | list[float] = 0.20,
    drift: float = 0.03,
    trend_persistence: float = 0.0,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """Geometric random walk with optional autocorrelated drift (to give trend
    strategies something to find). For testing plumbing only - results on
    synthetic data say nothing about real markets."""
    rng = np.random.default_rng(seed)
    vols = np.broadcast_to(np.asarray(annual_vol, dtype=float), (len(symbols),))
    daily_vol = vols / np.sqrt(TRADING_DAYS)
    shocks = rng.standard_normal((n_days, len(symbols))) * daily_vol
    regime = np.zeros_like(shocks)
    if trend_persistence > 0:
        for t in range(1, n_days):
            regime[t] = trend_persistence * regime[t - 1] + rng.standard_normal(len(symbols)) * daily_vol * 0.03
    rets = drift / TRADING_DAYS + regime + shocks
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame(prices, index=idx, columns=symbols)


def returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change()


def ewma_vol(prices: pd.DataFrame, span: int = 35, annualise: bool = True) -> pd.DataFrame:
    """EWMA standard deviation of daily returns, blended 70/30 with a long-run
    estimate so vol doesn't collapse in calm periods (standard practice in
    vol-targeted trend systems)."""
    r = returns(prices)
    short = r.ewm(span=span, min_periods=10).std()
    long = r.ewm(span=TRADING_DAYS * 2, min_periods=10).std()
    vol = 0.7 * short + 0.3 * long
    return vol * np.sqrt(TRADING_DAYS) if annualise else vol


def is_stale(prices: pd.DataFrame, as_of: pd.Timestamp, max_days: int) -> list[str]:
    """Symbols whose last valid price is more than `max_days` business days old."""
    stale = []
    for sym in prices.columns:
        last = prices[sym].last_valid_index()
        if last is None or len(pd.bdate_range(last, as_of)) - 1 > max_days:
            stale.append(sym)
    return stale
