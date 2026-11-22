"""Execution - the only module that may hold broker keys.

It accepts target weights *only* as a `RiskDecision` from the risk layer,
turns them into orders, applies fat-finger checks, routes large event-sleeve
trades to human approval, and sends orders to a broker.

PaperBroker is the default. AlpacaBroker talks to Alpaca's *paper* endpoint
unless ALPACA_LIVE=1 is set explicitly.
"""
from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from tradebot.risk.manager import RiskDecision

log = logging.getLogger(__name__)


@dataclass
class Order:
    symbol: str
    qty: float          # signed shares/contracts
    ref_price: float
    expected_notional: float
    sleeve_tag: str = ""

    @property
    def notional(self) -> float:
        return abs(self.qty * self.ref_price)


@dataclass
class Fill:
    symbol: str
    qty: float
    price: float
    commission: float


class Broker(ABC):
    @abstractmethod
    def equity(self) -> float: ...

    @abstractmethod
    def positions(self) -> dict[str, float]: ...

    @abstractmethod
    def submit(self, order: Order) -> Fill | None: ...


@dataclass
class PaperBroker(Broker):
    cash: float = 100_000.0
    slippage_bps: float = 2.0
    commission_per_share: float = 0.0
    prices: dict[str, float] = field(default_factory=dict)
    _pos: dict[str, float] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)

    def mark(self, prices: dict[str, float]) -> None:
        self.prices.update(prices)

    def equity(self) -> float:
        return self.cash + sum(q * self.prices.get(s, 0.0) for s, q in self._pos.items())

    def positions(self) -> dict[str, float]:
        return {s: q for s, q in self._pos.items() if q != 0}

    def submit(self, order: Order) -> Fill:
        px = self.prices.get(order.symbol, order.ref_price)
        px *= 1 + (self.slippage_bps / 1e4) * (1 if order.qty > 0 else -1)
        comm = abs(order.qty) * self.commission_per_share
        self.cash -= order.qty * px + comm
        self._pos[order.symbol] = self._pos.get(order.symbol, 0.0) + order.qty
        f = Fill(order.symbol, order.qty, px, comm)
        self.fills.append(f)
        return f


class AlpacaBroker(Broker):
    """US equities via alpaca-py (`pip install alpaca-py`). Paper by default."""

    def __init__(self):
        from alpaca.trading.client import TradingClient  # optional dependency
        live = os.environ.get("ALPACA_LIVE") == "1"
        self.client = TradingClient(os.environ["ALPACA_API_KEY_ID"], os.environ["ALPACA_API_SECRET_KEY"], paper=not live)

    def equity(self) -> float:
        return float(self.client.get_account().equity)

    def positions(self) -> dict[str, float]:
        return {p.symbol: float(p.qty) for p in self.client.get_all_positions()}

    def submit(self, order: Order) -> Fill | None:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        req = MarketOrderRequest(symbol=order.symbol, qty=abs(order.qty),
                                 side=OrderSide.BUY if order.qty > 0 else OrderSide.SELL,
                                 time_in_force=TimeInForce.DAY)
        self.client.submit_order(req)
        return None  # fills arrive asynchronously; reconcile in monitor/


class ApprovalQueue:
    """Mode 3 trades above a size threshold wait here until a human approves
    (e.g. via the Telegram/Slack notifier in monitor/)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, order: Order) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"status": "pending", **asdict(order)}) + "\n")

    def pending(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [r for r in map(json.loads, self.path.read_text().splitlines()) if r["status"] == "pending"]


@dataclass
class ExecutionReport:
    orders: list[Order] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    awaiting_approval: list[Order] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)


class Executor:
    def __init__(self, broker: Broker, fat_finger_multiple: float = 3.0, max_order_equity_frac: float = 0.25,
                 approvals: ApprovalQueue | None = None, approval_threshold_equity_frac: float = 0.02,
                 min_trade_notional: float = 50.0):
        self.broker = broker
        self.fat_finger_multiple = fat_finger_multiple
        self.max_order_equity_frac = max_order_equity_frac
        self.approvals = approvals
        self.approval_threshold = approval_threshold_equity_frac
        self.min_trade_notional = min_trade_notional

    def build_orders(self, decision: RiskDecision, prices: pd.Series,
                     event_symbols: set[str] = frozenset()) -> list[Order]:
        eq = self.broker.equity()
        cur = self.broker.positions()
        orders = []
        for sym, w in decision.targets.items():
            px = float(prices.get(sym, float("nan")))
            if not px or px != px:
                continue
            target_qty = w * eq / px
            delta = target_qty - cur.get(sym, 0.0)
            if abs(delta * px) < self.min_trade_notional:
                continue
            orders.append(Order(sym, round(delta, 4), px, abs(delta * px), "event" if sym in event_symbols else ""))
        return orders

    def execute(self, decision: RiskDecision, prices: pd.Series, event_symbols: set[str] = frozenset(),
                expected_trade_weights: pd.Series | None = None) -> ExecutionReport:
        """`expected_trade_weights`: the weight change the risk layer expects
        (target - its own view of current). Computed independently of the
        broker's positions, so a position/units mismatch shows up as a
        fat-finger rejection instead of a huge order. When the kill switch is
        tripped, flattening orders bypass the size checks."""
        rep = ExecutionReport()
        eq = self.broker.equity()
        for o in self.build_orders(decision, prices, event_symbols):
            if expected_trade_weights is not None:
                o.expected_notional = abs(float(expected_trade_weights.get(o.symbol, 0.0))) * eq
            too_far = o.notional > self.fat_finger_multiple * max(o.expected_notional, self.min_trade_notional)
            too_big = o.notional > self.max_order_equity_frac * eq
            if not decision.kill_switch and (too_far or too_big):
                rep.rejected.append(f"{o.symbol}: notional {o.notional:,.0f} failed fat-finger check")
                continue
            if o.sleeve_tag == "event" and self.approvals and o.notional > self.approval_threshold * eq:
                self.approvals.add(o)
                rep.awaiting_approval.append(o)
                continue
            rep.orders.append(o)
            f = self.broker.submit(o)
            if f:
                rep.fills.append(f)
        return rep
