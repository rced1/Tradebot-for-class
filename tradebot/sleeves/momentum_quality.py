"""Sleeve C - cross-sectional momentum + quality (25% of risk, Phase 2).

12-1 month momentum (skip the most recent month to avoid short-term reversal)
blended with a profitability score. Rebalanced monthly. In Mode 2 the Claude
agent's conviction scores become an extra feature (`agent_scores`), with a
small weight, once the ledger has 6+ months of history.

The design mentions an optional LightGBM ranker; this implementation uses a
transparent linear rank blend so it can be inspected and backtested first.
"""
from __future__ import annotations

import pandas as pd

from .base import FORECAST_CAP, Sleeve


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank mapped to [-1, 1] each date."""
    r = df.rank(axis=1, pct=True)
    return (r - 0.5) * 2


def momentum_12_1(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.shift(21) / prices.shift(252) - 1


class MomentumQualitySleeve(Sleeve):
    name = "momentum_quality"

    def __init__(self, w_mom: float = 0.6, w_quality: float = 0.4, w_agent: float = 0.0,
                 long_only: bool = True, top_frac: float = 0.2):
        self.w_mom, self.w_quality, self.w_agent = w_mom, w_quality, w_agent
        self.long_only = long_only
        self.top_frac = top_frac

    def forecasts(self, prices: pd.DataFrame, profitability: pd.DataFrame | None = None,
                  agent_scores: pd.DataFrame | None = None, **_) -> pd.DataFrame:
        score = self.w_mom * cs_rank(momentum_12_1(prices))
        total_w = self.w_mom
        if profitability is not None:
            score = score.add(self.w_quality * cs_rank(profitability.reindex_like(prices).ffill()), fill_value=0)
            total_w += self.w_quality
        if agent_scores is not None and self.w_agent > 0:
            score = score.add(self.w_agent * agent_scores.reindex_like(prices).fillna(0), fill_value=0)
            total_w += self.w_agent
        score = score / total_w

        # Monthly rebalance: the score observed at each month-end is held
        # through the following month (shift(1) => trade the next day).
        is_month_end = score.index.to_series().groupby(score.index.to_period("M")).transform("max") == score.index
        held = score.loc[is_month_end.values].reindex(score.index).ffill().shift(1)

        cutoff = 1 - 2 * self.top_frac  # top 20% => rank score above 0.6
        longs = (held > cutoff).astype(float)
        fc = longs * 10.0
        if not self.long_only:
            fc = fc - (held < -cutoff).astype(float) * 10.0
        return fc.clip(-FORECAST_CAP, FORECAST_CAP).fillna(0.0)
