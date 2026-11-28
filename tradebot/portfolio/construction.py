"""Portfolio construction: vol targeting, forecast combination, buffers.

  weight_i = forecast_i/10 x (sleeve_vol_target / instrument_vol_i) x IDM / N

Sleeve weights are summed, then a portfolio-level overlay scales the book to
the portfolio vol target (capped at the half-Kelly level). A no-trade buffer
keeps small changes from generating turnover.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tradebot.data.prices import TRADING_DAYS, ewma_vol

from ..sleeves.base import AVG_ABS_FORECAST

MAX_IDM = 2.5


def half_kelly_vol(backtest_sharpe: float, haircut: float = 0.5, kelly_fraction: float = 0.5) -> float:
    """Kelly-optimal portfolio vol equals the Sharpe ratio (g* ~ SR^2/2 at that
    vol). Use half of Kelly, computed from a Sharpe cut by `haircut` for decay."""
    return max(0.0, kelly_fraction * haircut * backtest_sharpe)


def expected_growth(sharpe: float, vol: float) -> float:
    """Geometric growth at a given vol for a strategy with Sharpe `sharpe`:
    g = SR*vol - vol^2/2 (max SR^2/2 at vol = SR)."""
    return sharpe * vol - vol ** 2 / 2


def instrument_diversification_multiplier(returns: pd.DataFrame, weights: np.ndarray | None = None,
                                          lookback: int = 500) -> float:
    r = returns.tail(lookback).dropna(how="all", axis=1)
    if r.shape[1] < 2:
        return 1.0
    corr = r.corr().fillna(0).clip(lower=0).values  # floor negative correlations at 0 (conservative)
    w = np.full(r.shape[1], 1 / r.shape[1]) if weights is None else weights
    return float(min(MAX_IDM, 1 / math.sqrt(max(w @ corr @ w, 1e-9))))


def sleeve_weights(forecasts: pd.DataFrame, inst_vol: pd.DataFrame, sleeve_vol_target: float,
                   idm: float) -> pd.DataFrame:
    """Notional weights (fraction of equity) for one sleeve."""
    active = forecasts.columns[(forecasts != 0).any()]
    n = max(len(active), 1)
    w = (forecasts / AVG_ABS_FORECAST) * (sleeve_vol_target / inst_vol) * idm / n
    return w.replace([np.inf, -np.inf], 0).fillna(0.0)


def combine_sleeves(prices: pd.DataFrame, sleeve_forecasts: dict[str, pd.DataFrame],
                    risk_shares: dict[str, float], vol_target: float) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Each sleeve gets vol_target x share (renormalised over sleeves present).
    The sum is not yet vol-targeted at the portfolio level."""
    vol = ewma_vol(prices)
    rets = prices.pct_change()
    total_share = sum(risk_shares[k] for k in sleeve_forecasts) or 1.0
    per = {}
    for name, fc in sleeve_forecasts.items():
        fc = fc.reindex_like(prices).fillna(0.0)
        cols = fc.columns[(fc != 0).any()]
        idm = instrument_diversification_multiplier(rets[cols]) if len(cols) else 1.0
        target = vol_target * risk_shares[name] / total_share
        per[name] = sleeve_weights(fc, vol, target, idm)
    total = sum(per.values()) if per else pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    return total, per


def vol_target_overlay(weights: pd.DataFrame, prices: pd.DataFrame, vol_target: float,
                       lookback: int = 60, max_leverage: float = 4.0, max_scale: float = 2.0) -> pd.DataFrame:
    """Scale the book so its ex-ante vol (from recent covariance) hits the
    target. Uses only data up to each date."""
    rets = prices.pct_change()
    scales = pd.Series(1.0, index=weights.index)
    for i in range(lookback, len(weights)):
        w = weights.iloc[i].values
        if not np.any(w):
            continue
        cov = rets.iloc[i - lookback:i].cov().fillna(0).values * TRADING_DAYS
        port_vol = math.sqrt(max(w @ cov @ w, 1e-12))
        scales.iloc[i] = min(vol_target / port_vol, max_scale)
    scaled = weights.mul(scales, axis=0)
    gross = scaled.abs().sum(axis=1)
    lev_cap = (max_leverage / gross).clip(upper=1.0).fillna(1.0)
    return scaled.mul(lev_cap, axis=0)


def apply_buffer(target: pd.Series, current: pd.Series, buffer_frac: float = 0.10) -> pd.Series:
    """No-trade buffer: only move a position when it is more than
    `buffer_frac` of its own target size (or of the average absolute target)
    away; then trade to the edge of the buffer, not the centre. A zero
    target means exit, so it gets no buffer and the position closes fully."""
    target, current = target.align(current, fill_value=0.0)
    width = buffer_frac * np.maximum(target.abs(), target.abs().mean())
    width = width.where(target != 0, 0.0)
    lo, hi = target - width, target + width
    return current.clip(lower=lo, upper=hi)


def buffered_path(weights: pd.DataFrame, buffer_frac: float = 0.10) -> pd.DataFrame:
    out = weights.copy()
    held = pd.Series(0.0, index=weights.columns)
    for i, (_, row) in enumerate(weights.iterrows()):
        held = apply_buffer(row, held, buffer_frac)
        out.iloc[i] = held.values
    return out
