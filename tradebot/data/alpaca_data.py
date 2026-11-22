"""Daily closes from Alpaca's market-data API (same keys as the paper account).

Prices are split- and dividend-adjusted (Adjustment.ALL), so returns include
dividends. History is refetched in full each run because dividend adjustments
rewrite the past; a CSV copy is cached for the agent and the ledger scorer.

The free plan can't query SIP data from the last 15 minutes, so requests end
20 minutes ago and fall back to the IEX feed if SIP is refused.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from tradebot.env import alpaca_keys

log = logging.getLogger(__name__)


def _client():
    from alpaca.data.historical import StockHistoricalDataClient
    key, secret = alpaca_keys()
    return StockHistoricalDataClient(key, secret)


def fetch_daily_closes(symbols: list[str], years: float = 5.0, end: datetime | None = None,
                       client=None) -> pd.DataFrame:
    """Wide DataFrame (date index, one column per symbol) of adjusted closes."""
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = client or _client()
    end = end or datetime.now(timezone.utc) - timedelta(minutes=20)
    start = end - timedelta(days=int(365.25 * years))
    preferred = os.environ.get("ALPACA_DATA_FEED", "sip").lower()
    feeds = [DataFeed.SIP, DataFeed.IEX] if preferred == "sip" else [DataFeed.IEX]
    last_err = None
    for feed in feeds:
        try:
            req = StockBarsRequest(symbol_or_symbols=sorted(set(symbols)), timeframe=TimeFrame.Day,
                                   start=start, end=end, adjustment=Adjustment.ALL, feed=feed)
            df = client.get_stock_bars(req).df
            break
        except APIError as e:
            last_err = e
            log.warning("Alpaca %s feed refused (%s); trying next feed", feed.value, e)
    else:
        raise RuntimeError(f"could not fetch bars from Alpaca: {last_err}")
    if df.empty:
        return pd.DataFrame(columns=sorted(set(symbols)), dtype=float)
    closes = df["close"].unstack(level="symbol")
    # Bars are stamped at midnight New York time; keep the trading date only.
    closes.index = pd.DatetimeIndex(pd.to_datetime(closes.index).tz_convert("America/New_York").date)
    closes.index.name = "date"
    missing = sorted(set(symbols) - set(closes.columns))
    if missing:
        log.warning("no Alpaca bars for %s", missing)
    return closes.sort_index().astype(float)


def save_cache(prices: pd.DataFrame, path: Path) -> None:
    """Merge into the CSV cache (new values win)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        prices = prices.combine_first(old)
    prices.sort_index().to_csv(path)


class AlpacaPriceProvider:
    """Callable for the agent's price tool and the ledger scorer: fetches any
    symbols it doesn't have yet, once per process."""

    def __init__(self, cache_path: Path, years: float = 1.0):
        self.cache_path = Path(cache_path)
        self.years = years
        self._px = pd.read_csv(self.cache_path, index_col=0, parse_dates=True) if self.cache_path.exists() else pd.DataFrame()
        self._fetched: set[str] = set()

    def __call__(self, symbols: list[str] | None = None) -> pd.DataFrame:
        need = [s for s in (symbols or []) if s not in self._fetched]
        if need:
            try:
                fresh = fetch_daily_closes(need, years=self.years)
                self._px = fresh.combine_first(self._px) if not self._px.empty else fresh
                save_cache(fresh, self.cache_path)
            except Exception as e:  # tool errors are reported back to the model
                log.warning("price fetch failed for %s: %s", need, e)
            self._fetched.update(need)
        return self._px
