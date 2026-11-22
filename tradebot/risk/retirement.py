"""Retire/downweight triggers from 'Expected performance, retirement and
failure modes'. Returns reasons; a human makes the call. One bad year for
trend is normal and is not, by itself, a trigger."""
from __future__ import annotations

import math

import pandas as pd

from tradebot.backtest.stats import max_drawdown, norm_cdf, sharpe
from tradebot.data.prices import TRADING_DAYS


def prob_true_sharpe_below_zero(r: pd.Series) -> float:
    """P(true SR < 0) given the observed live SR, using its standard error."""
    r = r.dropna()
    n = len(r)
    if n < 20:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    se = math.sqrt((1 + 0.5 * sr ** 2) / n)
    return 1 - norm_cdf(sr / se)


def sleeve_triggers(live_returns: pd.Series, worst_backtest_dd: float, expected_sharpe: float,
                    realized_cost: float | None = None, modeled_cost: float | None = None,
                    other_sleeves: pd.DataFrame | None = None) -> list[str]:
    out = []
    dd = max_drawdown(live_returns)
    if dd < 1.5 * worst_backtest_dd:
        out.append(f"live drawdown {dd:.1%} beyond 1.5x worst backtest ({worst_backtest_dd:.1%})")
    window = live_returns.tail(TRADING_DAYS * 3)
    if len(window) >= TRADING_DAYS * 2 and expected_sharpe > 0.5:
        if sharpe(window) < 0 and prob_true_sharpe_below_zero(window) > 0.8:
            out.append("rolling 24-36m Sharpe < 0 with >80% probability true Sharpe < 0")
    if realized_cost is not None and modeled_cost and realized_cost > 2 * modeled_cost:
        out.append(f"realized costs {realized_cost:.4f} > 2x modeled {modeled_cost:.4f}")
    if other_sleeves is not None:
        corr = other_sleeves.tail(TRADING_DAYS).corrwith(live_returns.tail(TRADING_DAYS))
        for name, c in corr.items():
            if c > 0.7:
                out.append(f"correlation with {name} {c:.2f} > 0.7")
    return out


def event_sleeve_triggers(scores: list[dict], as_of: pd.Timestamp) -> list[str]:
    """Agent-specific triggers over a rolling 6 months of scored signals."""
    if not scores:
        return []
    df = pd.DataFrame(scores)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True).dt.tz_localize(None)
    recent = df[df["created_at"] >= pd.Timestamp(as_of) - pd.DateOffset(months=6)]
    out = []
    if len(recent) >= 50:
        if recent["excess_return"].mean() < 0:
            out.append("net excess return < 0 over rolling 6 months (>= 50 signals)")
        ic = recent[["conviction", "excess_return"]].rank().corr().iloc[0, 1]
        if not (ic > 0):
            out.append(f"information coefficient {ic:.3f} <= 0")
    if len(recent) >= 20 and recent["pre_signal_share"].mean() > 0.5:
        out.append("most of the price move happens before the signal")
    # Side-by-side prompt/model versions on paper: newest underperforming oldest.
    if recent["prompt_version"].nunique() > 1:
        by = recent.groupby("prompt_version")["excess_return"].agg(["mean", "count"])
        newest = recent.sort_values("created_at")["prompt_version"].iloc[-1]
        others = by.drop(newest)
        if by.loc[newest, "count"] >= 20 and (others["mean"] > by.loc[newest, "mean"]).any():
            out.append(f"prompt version {newest} underperforms an older version")
    return out
