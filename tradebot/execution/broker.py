"""Execution - the only module that may hold broker keys.

It accepts target weights *only* as a `RiskDecision` from the risk layer,
turns them into orders, applies fat-finger checks, routes large event-sleeve
trades to human approval, and sends orders to a broker.

PaperBroker is a local simulator whose account persists to a JSON file.
AlpacaBroker talks to Alpaca's *paper* endpoint unless ALPACA_LIVE=1 is set
explicitly.
"""
from __future__ import annotations

import json
import logging
import math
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
    name = "broker"

    @abstractmethod
    def equity(self) -> float: ...

    @abstractmethod
    def positions(self) -> dict[str, float]: ...

    @abstractmethod
    def submit(self, order: Order) -> Fill | None: ...

    def last_equity(self) -> float | None:
        """Equity at the previous close, if the broker knows it."""
        return None

    def prepare(self) -> None:
        """Called once before a batch of orders (e.g. cancel stale open orders)."""


@dataclass
class PaperBroker(Broker):
    cash: float = 100_000.0
    slippage_bps: float = 2.0
    commission_per_share: float = 0.0
    prices: dict[str, float] = field(default_factory=dict)
    _pos: dict[str, float] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    name = "local"

    def mark(self, prices: dict[str, float]) -> None:
        self.prices.update({k: v for k, v in prices.items() if v == v})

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

    # --- persistence, so the local paper account carries over between runs ---
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"cash": self.cash, "positions": self._pos, "prices": self.prices,
                                          "slippage_bps": self.slippage_bps}, indent=1))

    @classmethod
    def load(cls, path: Path, starting_cash: float = 100_000.0) -> "PaperBroker":
        p = Path(path)
        if not p.exists():
            return cls(cash=starting_cash)
        d = json.loads(p.read_text())
        return cls(cash=d["cash"], slippage_bps=d.get("slippage_bps", 2.0), prices=d.get("prices", {}),
                   _pos=d.get("positions", {}))


class AlpacaBroker(Broker):
    """US stocks/ETFs via alpaca-py. Paper unless ALPACA_LIVE=1.

    Alpaca rules handled here:
      * short positions must be whole shares, and one order can't go from
        long to short - crossing orders are split into close + open;
      * fractional orders only for fractionable assets (DAY market orders);
      * orders sent outside market hours queue for the next session.
    """
    name = "alpaca"

    def __init__(self, client=None):
        from tradebot.env import alpaca_keys
        if client is None:
            from alpaca.trading.client import TradingClient
            key, secret = alpaca_keys()
            self.live = os.environ.get("ALPACA_LIVE") == "1"
            client = TradingClient(key, secret, paper=not self.live)
        else:
            self.live = False
        self.client = client
        self._pos: dict[str, float] | None = None
        self._assets: dict[str, object] = {}
        self.submitted: list[dict] = []
        self.notes: list[str] = []

    def account(self):
        return self.client.get_account()

    def equity(self) -> float:
        return float(self.account().equity)

    def last_equity(self) -> float | None:
        le = getattr(self.account(), "last_equity", None)
        return float(le) if le not in (None, "") else None

    def positions(self) -> dict[str, float]:
        out = {}
        for p in self.client.get_all_positions():
            q = float(p.qty)
            side = str(getattr(p, "side", "")).lower()
            if "short" in side and q > 0:
                q = -q
            out[p.symbol] = q
        self._pos = dict(out)
        return out

    def prepare(self) -> None:
        acct = self.account()
        if getattr(acct, "trading_blocked", False) or getattr(acct, "account_blocked", False):
            raise RuntimeError("Alpaca account is blocked from trading")
        # A daily rebalancer owns this account: stale orders from an earlier run
        # would double up with today's, so cancel them first.
        self.client.cancel_orders()
        self.positions()

    def _asset(self, symbol: str):
        if symbol not in self._assets:
            self._assets[symbol] = self.client.get_asset(symbol)
        return self._assets[symbol]

    def plan_qtys(self, symbol: str, delta: float) -> list[float]:
        """Turn a desired change into the order quantities Alpaca will accept."""
        if self._pos is None:
            self.positions()
        cur = self._pos.get(symbol, 0.0)
        target = cur + delta
        asset = self._asset(symbol)
        fractionable = bool(getattr(asset, "fractionable", False))

        def whole(x: float) -> float:
            return float(math.trunc(x))  # toward zero: never oversize

        if target < 0 and not getattr(asset, "shortable", False):
            # Can't short it here: go flat instead (closing any long).
            log.warning("%s is not shortable at Alpaca; target clamped to 0", symbol)
            self.notes.append(f"{symbol}: not shortable at Alpaca, held flat instead of short")
            target = 0.0
        if cur * target < 0:
            # Crossing zero. Alpaca rejects opening the new side while the
            # closing order is still pending, so close today and let the next
            # daily run open the other side.
            self.notes.append(f"{symbol}: flipping sides - closing today, opening next run")
            return [-cur]
        legs = []
        if target < 0:                             # shorts: whole shares only
            leg = whole(target) - cur
        else:
            leg = target - cur
            if not fractionable or cur < 0:
                leg = whole(target) - whole(cur)
            else:
                leg = round(leg, 6)
        if abs(leg) > 0:
            legs.append(leg)
        return [q for q in legs if abs(q) > 1e-9]

    def submit(self, order: Order) -> Fill | None:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        for q in self.plan_qtys(order.symbol, order.qty):
            req = MarketOrderRequest(symbol=order.symbol, qty=abs(q),
                                     side=OrderSide.BUY if q > 0 else OrderSide.SELL,
                                     time_in_force=TimeInForce.DAY)
            res = self.client.submit_order(req)
            self._pos[order.symbol] = self._pos.get(order.symbol, 0.0) + q
            self.submitted.append({"symbol": order.symbol, "qty": q, "id": str(getattr(res, "id", ""))})
        return None  # fills arrive asynchronously; the next run reconciles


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
    errors: list[str] = field(default_factory=list)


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
        for sym in sorted(set(decision.targets.index) | set(cur)):
            w = float(decision.targets.get(sym, 0.0))
            px = float(prices.get(sym, float("nan")))
            if not px or px != px:
                continue
            target_qty = w * eq / px
            delta = target_qty - cur.get(sym, 0.0)
            if abs(delta * px) < self.min_trade_notional and not (w == 0 and cur.get(sym)):
                continue
            orders.append(Order(sym, round(delta, 6), px, abs(delta * px), "event" if sym in event_symbols else ""))
        return orders

    def execute(self, decision: RiskDecision, prices: pd.Series, event_symbols: set[str] = frozenset(),
                expected_trade_weights: pd.Series | None = None, dry_run: bool = False) -> ExecutionReport:
        """`expected_trade_weights`: the weight change the risk layer expects
        (target - its own view of current). A position/units mismatch then
        shows up as a fat-finger rejection instead of a huge order. When the
        kill switch is tripped, flattening orders bypass the size checks.
        `dry_run` builds and checks orders without sending them."""
        rep = ExecutionReport()
        if not dry_run:
            self.broker.prepare()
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
            if dry_run:
                continue
            try:
                f = self.broker.submit(o)
            except Exception as e:  # one rejected order must not stop the rest
                log.error("order %s %s failed: %s", o.symbol, o.qty, e)
                rep.errors.append(f"{o.symbol}: {e}")
                continue
            if f:
                rep.fills.append(f)
        return rep
