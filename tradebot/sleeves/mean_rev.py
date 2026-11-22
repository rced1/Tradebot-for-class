"""Sleeve D - short-horizon mean reversion (10% of risk, Year 2).

For each (asset, hedge) pair: rolling OLS hedge ratio, residual z-score, and
two filters before trading:
  * cointegration proxy - the residual must mean-revert (AR(1) half-life
    under `max_half_life` days);
  * regime filter - stand aside when the hedge's realised vol is in the top
    decile of its history (mean reversion breaks in stress).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FORECAST_CAP, Sleeve


def rolling_hedge_ratio(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    ly, lx = np.log(y), np.log(x)
    cov = ly.rolling(window).cov(lx)
    var = lx.rolling(window).var()
    return cov / var


def half_life(resid: pd.Series) -> float:
    r = resid.dropna()
    if len(r) < 30:
        return np.inf
    lag, delta = r.shift(1).iloc[1:], r.diff().iloc[1:]
    lag_c = lag - lag.mean()
    beta = (lag_c * (delta - delta.mean())).sum() / (lag_c ** 2).sum()
    if beta >= 0:
        return np.inf
    return float(-np.log(2) / np.log(1 + beta)) if beta > -1 else 0.5


class MeanReversionSleeve(Sleeve):
    name = "mean_rev"

    def __init__(self, pairs: list[tuple[str, str]], hedge_window: int = 120, z_window: int = 20,
                 entry_z: float = 1.0, max_half_life: float = 30.0, hl_window: int = 250):
        self.pairs = pairs
        self.hedge_window, self.z_window = hedge_window, z_window
        self.entry_z, self.max_half_life, self.hl_window = entry_z, max_half_life, hl_window

    def forecasts(self, prices: pd.DataFrame, **_) -> pd.DataFrame:
        out = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        for asset, hedge in self.pairs:
            y, x = prices[asset], prices[hedge]
            beta = rolling_hedge_ratio(y, x, self.hedge_window)
            resid = np.log(y) - beta * np.log(x)
            z = (resid - resid.rolling(self.z_window).mean()) / resid.rolling(self.z_window).std()

            # Half-life recomputed monthly to keep this cheap; uses past data only.
            hl = pd.Series(np.inf, index=prices.index)
            for i in range(self.hl_window, len(resid), 21):
                hl.iloc[i] = half_life(resid.iloc[i - self.hl_window:i])
            hl = hl.replace(np.inf, np.nan).ffill().fillna(np.inf)
            cointegrated = hl < self.max_half_life

            hedge_vol = np.log(x).diff().rolling(20).std()
            calm = hedge_vol < hedge_vol.expanding(min_periods=60).quantile(0.9)

            fc = (-z * 5).where(z.abs() > self.entry_z, 0.0).where(cointegrated & calm, 0.0)
            fc = fc.clip(-FORECAST_CAP, FORECAST_CAP).fillna(0.0)
            out[asset] += fc
            out[hedge] -= fc * beta.fillna(1.0)
        return out.clip(-FORECAST_CAP, FORECAST_CAP)
