"""Export the full Alpaca paper-account equity curve, orders, and activities.

Reads keys from .env via tradebot.env. Refuses to run if ALPACA_LIVE=1.
"""
from __future__ import annotations

import sys

import pandas as pd
from alpaca.common.enums import Sort
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest, GetPortfolioHistoryRequest

from tradebot.env import load_dotenv
from tradebot.execution.broker import AlpacaBroker


def portfolio_frame(client, created_at) -> pd.DataFrame:
    """Daily equity for the life of the account. period=all, else from created_at."""
    try:
        h = client.get_portfolio_history(
            GetPortfolioHistoryRequest(period="all", timeframe="1D")
        )
    except Exception as exc:
        print(f"period=all unavailable ({type(exc).__name__}: {exc}); using account start")
        h = client.get_portfolio_history(
            GetPortfolioHistoryRequest(start=created_at, timeframe="1D")
        )
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(h.timestamp, unit="s", utc=True),
            "equity": h.equity,
            "pnl": h.profit_loss,
            "pnl_pct": h.profit_loss_pct,
        }
    )
    for kind, values in (h.cashflow or {}).items():
        df[f"cashflow_{kind}"] = values
    return df


def all_orders(client) -> list:
    """Page Alpaca's 500-order cap until the account is exhausted."""
    orders: list = []
    seen: set[str] = set()
    until = None
    while True:
        kwargs = dict(
            status=QueryOrderStatus.ALL,
            limit=500,
            direction=Sort.DESC,
            nested=True,
        )
        if until is not None:
            kwargs["until"] = until
        batch = client.get_orders(GetOrdersRequest(**kwargs))
        if not batch:
            break
        fresh = []
        for order in batch:
            oid = str(order.id)
            if oid in seen:
                continue
            seen.add(oid)
            fresh.append(order)
        if not fresh:
            break
        orders.extend(fresh)
        until = batch[-1].submitted_at
        print(f"orders page {len(batch)}  total {len(orders)}  oldest {until}")
        if len(batch) < 500:
            break
    return orders


def all_activities(client) -> list[dict]:
    """Every account activity (fills, dividends, journals, fees)."""
    rows: list[dict] = []
    seen: set[str] = set()
    page_token = None
    while True:
        params: dict = {"page_size": 100, "direction": "desc"}
        if page_token:
            params["page_token"] = page_token
        batch = client.get("/account/activities", params)
        if not isinstance(batch, list) or not batch:
            break
        fresh = []
        for row in batch:
            aid = str(row.get("id"))
            if aid in seen:
                continue
            seen.add(aid)
            fresh.append(row)
        if not fresh:
            break
        rows.extend(fresh)
        page_token = str(batch[-1].get("id"))
        print(f"activities page {len(batch)}  total {len(rows)}")
        if len(batch) < 100:
            break
    return rows


def main() -> int:
    loaded = load_dotenv()
    print("env keys loaded:", ", ".join(loaded) or "(already in environment)")
    broker = AlpacaBroker()
    if broker.live:
        print("ALPACA_LIVE=1 is set. Refusing to export a live account.", file=sys.stderr)
        return 2
    client = broker.client
    account = client.get_account()
    print(
        f"paper account  status={account.status}  "
        f"created={account.created_at}  equity={account.equity}  "
        f"last_equity={account.last_equity}"
    )

    equity = portfolio_frame(client, account.created_at)
    equity.to_csv("equity_history.csv", index=False)
    if equity.empty:
        print("equity_history.csv: 0 rows")
    else:
        print(
            f"equity_history.csv: {len(equity)} rows  "
            f"{equity['date'].min()} -> {equity['date'].max()}  "
            f"latest equity={equity['equity'].iloc[-1]}"
        )

    orders = all_orders(client)
    order_frame = pd.DataFrame([o.model_dump(mode="json") for o in orders])
    order_frame.to_csv("orders.csv", index=False)
    print(f"orders.csv: {len(order_frame)} rows")

    activities = all_activities(client)
    activity_frame = pd.json_normalize(activities) if activities else pd.DataFrame()
    activity_frame.to_csv("activities.csv", index=False)
    print(f"activities.csv: {len(activity_frame)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
