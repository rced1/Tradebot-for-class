"""Sleeve B - carry (15% of risk, Phase 2).

Signal = annualised roll yield / annualised vol. Roll yield for futures is
(near - far) / far scaled to a year; for FX forwards it is the rate
differential. Both come in through `carry_annual`, computed by the data layer.
"""
from __future__ import annotations

import pandas as pd

from tradebot.data.prices import ewma_vol

from .base import Sleeve, scale_and_cap


def roll_yield_annual(near: pd.DataFrame, far: pd.DataFrame, months_between: float = 3.0) -> pd.DataFrame:
    """Annualised roll yield from two adjacent contracts' prices."""
    return (near - far) / far * (12.0 / months_between)


class CarrySleeve(Sleeve):
    name = "carry"

    def __init__(self, smooth_span: int = 30):
        self.smooth_span = smooth_span

    def forecasts(self, prices: pd.DataFrame, carry_annual: pd.DataFrame | None = None, **_) -> pd.DataFrame:
        if carry_annual is None:
            return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        carry = carry_annual.reindex_like(prices).ffill()
        raw = (carry / ewma_vol(prices)).ewm(span=self.smooth_span).mean()
        return scale_and_cap(raw).fillna(0.0)
