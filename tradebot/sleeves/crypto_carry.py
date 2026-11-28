"""Sleeve E - opportunistic crypto carry (0-10% of risk, Year 2).

Delta-neutral basis trade: long spot, short perpetual/quarterly. Only on when
the annualised basis or funding exceeds T-bills + 5%. The forecast is for the
*basis trade* as a unit (one column per coin), never a directional bet.
"""
from __future__ import annotations

import pandas as pd

from .base import Sleeve

HURDLE_OVER_TBILL = 0.05


class CryptoCarrySleeve(Sleeve):
    name = "crypto_carry"

    def __init__(self, hurdle: float = HURDLE_OVER_TBILL, exit_buffer: float = 0.02):
        self.hurdle = hurdle
        self.exit_buffer = exit_buffer  # hysteresis so it doesn't flap at the threshold

    def forecasts(self, prices: pd.DataFrame, basis_annual: pd.DataFrame | None = None,
                  tbill_annual: pd.Series | float = 0.04, **_) -> pd.DataFrame:
        if basis_annual is None:
            return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        tb = tbill_annual if isinstance(tbill_annual, float) else tbill_annual.reindex(basis_annual.index).ffill()
        excess = basis_annual.sub(tb, axis=0) if not isinstance(tb, float) else basis_annual - tb
        out = pd.DataFrame(0.0, index=basis_annual.index, columns=basis_annual.columns)
        for col in basis_annual.columns:
            on = False
            for i, v in enumerate(excess[col].values):
                if not on and v > self.hurdle:
                    on = True
                elif on and v < self.hurdle - self.exit_buffer:
                    on = False
                out.iloc[i, out.columns.get_loc(col)] = 10.0 if on else 0.0
        return out.shift(1).fillna(0.0)
