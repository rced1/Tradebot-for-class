"""One daily paper-trading cycle.

  prices -> sleeve forecasts -> portfolio targets -> buffer -> risk layer ->
  orders -> broker -> state + run log + alert

Meant to run once a day after the US close (13:30 Pacific). Orders sent then
are DAY market orders that queue for the next session's open. The run
refuses to fire twice on the same date unless forced.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from tradebot.agent.ledger import SignalLedger
from tradebot.config import Settings
from tradebot.data.prices import ewma_vol, is_stale
from tradebot.execution.broker import Broker, Executor
from tradebot.execution.state import AccountState
from tradebot.monitor.alerts import alert, reconcile
from tradebot.portfolio.construction import apply_buffer, combine_sleeves, vol_target_overlay
from tradebot.risk.manager import KillSwitch, RiskManager, RiskState

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")


def build_sleeves(names) -> dict:
    from tradebot.sleeves.carry import CarrySleeve
    from tradebot.sleeves.momentum_quality import MomentumQualitySleeve
    from tradebot.sleeves.trend import TrendSleeve
    table = {"trend": TrendSleeve, "carry": CarrySleeve, "momentum_quality": MomentumQualitySleeve}
    return {n: table[n]() for n in names}


@dataclass
class DailyResult:
    date: str
    broker: str
    dry_run: bool
    equity: float
    drawdown: float
    targets: dict
    current_weights: dict
    orders: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    vetoes: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    reconciliation: list = field(default_factory=list)
    skipped: str = ""


def current_weights(broker: Broker, prices: pd.Series, equity: float) -> pd.Series:
    pos = broker.positions()
    return pd.Series({s: q * float(prices.get(s, 0.0)) / equity for s, q in pos.items()}, dtype=float)


def run_daily(settings: Settings, broker: Broker, prices: pd.DataFrame, dry_run: bool = False,
              force: bool = False, now: datetime | None = None,
              mark_prices: pd.Series | None = None) -> DailyResult:
    P = settings.paper
    now = now or datetime.now(ET)
    today = now.astimezone(ET).date().isoformat()
    state_path = settings.data_dir / f"account_state_{broker.name}.json"
    state = AccountState.load(state_path)
    state.broker = broker.name

    if state.last_run_date == today and not force and not dry_run:
        return DailyResult(today, broker.name, dry_run, broker.equity(), 0.0, {}, {},
                           skipped=f"already ran on {today}; use --force to run again")

    prices = prices.dropna(how="all")
    last_px = prices.ffill().iloc[-1]
    # Holdings outside the universe get a zero target (they are sold); they
    # only need a current price, passed in as `mark_prices`.
    if mark_prices is not None:
        last_px = last_px.combine_first(mark_prices.dropna())
    unpriced = sorted(s for s in broker.positions() if s not in last_px.index or last_px[s] != last_px[s])
    equity = broker.equity()

    # Reconcile what the last run expected against what the broker holds now.
    recon = reconcile(state.expected_positions, broker.positions(), tol=0.02) if state.expected_positions else []

    # --- forecasts -> targets ---
    sleeves = build_sleeves(P.sleeves)
    fc = {k: s.forecasts(prices) for k, s in sleeves.items()}
    raw, _ = combine_sleeves(prices, fc, {k: settings.sleeves[k].risk_share for k in sleeves},
                             settings.risk.portfolio_vol_target)
    model_targets = vol_target_overlay(raw, prices, settings.risk.portfolio_vol_target).iloc[-1].fillna(0.0)
    cur_w = current_weights(broker, last_px, equity).reindex(model_targets.index.union(
        pd.Index(list(broker.positions()))), fill_value=0.0)
    targets = apply_buffer(model_targets.reindex(cur_w.index, fill_value=0.0), cur_w, P.buffer_frac)

    # --- risk layer ---
    state.record_equity(today, equity)
    last_eq = broker.last_equity()
    day_pnl = equity - last_eq if last_eq else 0.0
    as_of = pd.Timestamp(today)
    rstate = RiskState(
        equity=equity, high_water_mark=state.high_water_mark, day_pnl=day_pnl,
        expected_daily_vol=settings.risk.portfolio_vol_target / 16, as_of=as_of,
        stale_symbols=is_stale(prices, as_of, settings.risk.max_data_staleness_days),
        # Flags are checked at the actual run time (UTC), not midnight, so a flag
        # raised by this morning's agent sweep applies to this afternoon's run.
        risk_flags=SignalLedger(settings.ledger_path).active_risk_flags(pd.Timestamp(now).tz_convert("UTC")),
        margin_rates={s: P.etf_margin_rate for s in targets.index},
    )
    rm = RiskManager(settings.risk, KillSwitch(settings.data_dir / "KILL"))
    vols = ewma_vol(prices).iloc[-1].reindex(targets.index).fillna(0.2)
    decision = rm.check(targets, cur_w, vols, rstate)

    # --- execution ---
    ex = Executor(broker, max_order_equity_frac=P.max_order_equity_frac, min_trade_notional=P.min_trade_notional)
    expected_change = decision.targets.reindex(cur_w.index.union(decision.targets.index), fill_value=0.0) \
        - cur_w.reindex(cur_w.index.union(decision.targets.index), fill_value=0.0)
    rep = ex.execute(decision, last_px, expected_trade_weights=expected_change, dry_run=dry_run)

    res = DailyResult(
        date=today, broker=broker.name, dry_run=dry_run, equity=equity, drawdown=rstate.drawdown,
        targets={k: round(v, 4) for k, v in decision.targets.items() if abs(v) > 1e-6},
        current_weights={k: round(v, 4) for k, v in cur_w.items() if abs(v) > 1e-6},
        orders=[{"symbol": o.symbol, "qty": o.qty, "ref_price": o.ref_price, "notional": round(o.notional, 2)}
                for o in rep.orders],
        rejected=rep.rejected, errors=rep.errors, vetoes=decision.vetoes, notes=decision.notes,
        reconciliation=recon,
    )
    res.notes += getattr(broker, "notes", [])
    if unpriced:
        res.notes.append(f"held but no price, left untouched: {unpriced}")

    if not dry_run:
        # Holdings expected once today's orders fill. Both brokers keep a local
        # book updated by successful submits (Alpaca's fills come at the next
        # open), so read that rather than re-querying the broker.
        exp = dict(getattr(broker, "_pos", None) or {})
        state.expected_positions = {s: q for s, q in exp.items() if abs(q) > 1e-9}
        state.last_run_date = today
        state.save(state_path)
        log_dir = settings.data_dir / "runs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{today}_{broker.name}.json").write_text(json.dumps(res.__dict__, indent=1, default=float))
        if rep.errors or rep.rejected or decision.vetoes or recon or decision.kill_switch:
            alert(f"tradebot {today}: {len(rep.orders)} orders, {len(rep.errors)} errors, "
                  f"{len(rep.rejected)} rejected, vetoes={decision.vetoes[:3]}, recon={recon[:3]}")
    return res
