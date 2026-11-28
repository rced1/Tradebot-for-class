"""Common sleeve interface.

A sleeve turns market data into *forecasts*: a number per instrument per day on
a fixed scale where +10 is an average long, +20 is the cap, and the sign is
direction. Portfolio construction converts forecasts to positions; sleeves
never size positions or touch brokers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

FORECAST_CAP = 20.0
AVG_ABS_FORECAST = 10.0


class Sleeve(ABC):
    name: str = "base"

    @abstractmethod
    def forecasts(self, prices: pd.DataFrame, **data) -> pd.DataFrame:
        """Return a DataFrame shaped like `prices` with capped forecasts."""


def scale_and_cap(raw: pd.DataFrame, window: int = 500) -> pd.DataFrame:
    """Rescale a raw signal so its average absolute value is ~10, using only
    past data (expanding/rolling mean of |raw|), then cap at +/-20."""
    avg_abs = raw.abs().expanding(min_periods=20).mean() if window is None else \
        raw.abs().rolling(window, min_periods=20).mean()
    # Pool across instruments for stability.
    pooled = avg_abs.mean(axis=1)
    scaled = raw.div(pooled.replace(0, float("nan")), axis=0) * AVG_ABS_FORECAST
    return scaled.clip(-FORECAST_CAP, FORECAST_CAP)
