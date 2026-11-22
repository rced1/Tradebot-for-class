"""Vectorised daily backtester for the quant sleeves.

Weights decided with data up to the close of day t are applied to returns of
day t+1 (no look-ahead). Costs = turnover x (spread/2 + commission + slippage)
per instrument. The drawdown ladder is applied in-loop so the backtest sees
the same de-risking the live risk layer would.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tradebot.config import RiskLimits, Settings
from tradebot.portfolio.construction import buffered_path, combine_sleeves, vol_target_overlay
from tradebot.risk.manager import drawdown_multiplier
from tradebot.sleeves.base import Sleeve

from .stats import summary


@dataclass
class CostModel:
    """One-way cost in basis points of notional traded."""
    default_bps: float = 5.0
    per_symbol_bps: dict[str, float] = field(default_factory=dict)

    def bps(self, cols) -> pd.Series:
        return pd.Series({c: self.per_symbol_bps.get(c, self.default_bps) for c in cols})


@dataclass
class BacktestResult:
    returns: pd.Series            # net daily portfolio returns
    gross_returns: pd.Series
    weights: pd.DataFrame
    costs: pd.Series
    sleeve_returns: dict[str, pd.Series]
    stats: dict


def run_backtest(prices: pd.DataFrame, sleeves: dict[str, Sleeve], settings: Settings | None = None,
                 costs: CostModel | None = None, buffer_frac: float = 0.10, apply_ladder: bool = True,
                 **data) -> BacktestResult:
    s = settings or Settings()
    costs = costs or CostModel()
    risk: RiskLimits = s.risk
    shares = {k: (s.sleeves[k].risk_share or 0.10) for k in sleeves}

    forecasts = {name: sl.forecasts(prices, **data) for name, sl in sleeves.items()}
    raw, per_sleeve = combine_sleeves(prices, forecasts, shares, risk.portfolio_vol_target)
    w = vol_target_overlay(raw, prices, risk.portfolio_vol_target)
    w = buffered_path(w, buffer_frac)

    rets = prices.pct_change().fillna(0.0)
    held = w.shift(1).fillna(0.0)  # decided at t, earned over t+1
    cost_bps = costs.bps(prices.columns)

    if apply_ladder:
        # Path-dependent: recompute with the ladder multiplier applied each day.
        eq, hwm, mult = 1.0, 1.0, 1.0
        out_w = held.copy()
        gross, net, cst = [], [], []
        prev = pd.Series(0.0, index=prices.columns)
        for t in range(len(held)):
            dd = eq / hwm - 1
            mult = drawdown_multiplier(dd, risk.drawdown_ladder)
            row = held.iloc[t] * mult
            out_w.iloc[t] = row.values
            turnover = (row - prev).abs()
            c = float((turnover * cost_bps / 1e4).sum())
            g = float((row * rets.iloc[t]).sum())
            eq *= 1 + g - c
            hwm = max(hwm, eq)
            gross.append(g); cst.append(c); net.append(g - c)
            prev = row
            if mult == 0.0:  # flattened: in live trading a human must review; stop the backtest here
                break
        idx = held.index[: len(net)]
        held = out_w.iloc[: len(net)]
        gross_r, cost_r, net_r = pd.Series(gross, idx), pd.Series(cst, idx), pd.Series(net, idx)
    else:
        gross_r = (held * rets).sum(axis=1)
        cost_r = (held.diff().abs().fillna(held.abs()) * cost_bps / 1e4).sum(axis=1)
        net_r = gross_r - cost_r

    scale = (w.abs().sum(axis=1) / raw.abs().sum(axis=1)).replace([np.inf, -np.inf], 0).fillna(0)
    sleeve_rets = {k: (v.mul(scale, axis=0).shift(1).fillna(0) * rets).sum(axis=1).loc[net_r.index]
                   for k, v in per_sleeve.items()}

    # Skip warm-up (first ~year while slow EWMAs and vol estimates settle).
    warm = min(260, len(net_r) // 4)
    st = summary(net_r.iloc[warm:])
    st["avg_gross_leverage"] = float(held.abs().sum(axis=1).iloc[warm:].mean())
    st["annual_cost"] = float(cost_r.iloc[warm:].mean() * 256)
    return BacktestResult(net_r, gross_r, held, cost_r, sleeve_rets, st)
