"""Command line entry point: `python -m tradebot <command>`.

  backtest       run the quant sleeves on CSV or synthetic prices; logs the trial
  paper-step     one daily cycle: forecasts -> portfolio -> risk -> paper broker
  agent-run      one agent sweep: collect -> triage -> analyst -> red team -> ledger
  score-ledger   score signals whose horizon has passed; print metrics + gates
  verify-ledger  check the ledger's hash chain
  schedule       run the agent on its Pacific-time schedule (blocking)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from tradebot.config import SETTINGS


def _prices(args) -> pd.DataFrame:
    from tradebot.data.prices import load_csv_prices, synthetic_prices
    if getattr(args, "prices", None):
        return load_csv_prices(args.prices)
    syms = ["ES", "NQ", "ZN", "ZB", "GC", "CL", "6E", "6J", "HG", "ZC"]
    return synthetic_prices(syms, n_days=args.days, seed=args.seed, annual_vol=0.18, trend_persistence=0.97)


def _sleeves(names: list[str]):
    from tradebot.sleeves.carry import CarrySleeve
    from tradebot.sleeves.momentum_quality import MomentumQualitySleeve
    from tradebot.sleeves.trend import TrendSleeve
    table = {"trend": TrendSleeve, "carry": CarrySleeve, "momentum_quality": MomentumQualitySleeve}
    return {n: table[n]() for n in names}


def cmd_backtest(args) -> int:
    from tradebot.backtest.engine import run_backtest
    from tradebot.backtest.stats import TrialLedger, deflated_sharpe_ratio
    px = _prices(args)
    res = run_backtest(px, _sleeves(args.sleeves), SETTINGS)
    tl = TrialLedger(SETTINGS.trial_ledger_path)
    tl.record("+".join(args.sleeves), {"source": args.prices or f"synthetic seed={args.seed}"}, res.stats)
    dsr = deflated_sharpe_ratio(res.returns.iloc[260:], tl.n_trials(), tl.sharpes())
    print(json.dumps({"stats": res.stats, "deflated": dsr}, indent=2, default=float))
    if not args.prices:
        print("\nNote: synthetic prices test the plumbing only; they say nothing about real markets.")
    return 0


def cmd_paper_step(args) -> int:
    from tradebot.agent.ledger import SignalLedger
    from tradebot.data.prices import ewma_vol, is_stale
    from tradebot.execution.broker import Executor, PaperBroker
    from tradebot.portfolio.construction import combine_sleeves, vol_target_overlay
    from tradebot.risk.manager import KillSwitch, RiskManager, RiskState

    px = _prices(args)
    sl = _sleeves(args.sleeves)
    fc = {k: v.forecasts(px) for k, v in sl.items()}
    raw, _ = combine_sleeves(px, fc, {k: SETTINGS.sleeves[k].risk_share for k in sl}, SETTINGS.risk.portfolio_vol_target)
    targets = vol_target_overlay(raw, px, SETTINGS.risk.portfolio_vol_target).iloc[-1]
    vols = ewma_vol(px).iloc[-1]
    broker = PaperBroker(cash=args.equity)
    broker.mark(px.iloc[-1].to_dict())
    ledger = SignalLedger(SETTINGS.ledger_path)
    as_of = px.index[-1]
    state = RiskState(equity=broker.equity(), high_water_mark=broker.equity(), day_pnl=0.0,
                      expected_daily_vol=SETTINGS.risk.portfolio_vol_target / 16, as_of=as_of,
                      stale_symbols=is_stale(px, as_of, SETTINGS.risk.max_data_staleness_days),
                      risk_flags=ledger.active_risk_flags(as_of))
    rm = RiskManager(SETTINGS.risk, KillSwitch(SETTINGS.data_dir / "KILL"))
    decision = rm.check(targets, pd.Series(0.0, index=targets.index), vols, state)
    rep = Executor(broker).execute(decision, px.iloc[-1], expected_trade_weights=decision.targets)
    print(json.dumps({
        "targets": decision.targets.round(4).to_dict(), "vetoes": decision.vetoes, "notes": decision.notes,
        "orders": [o.__dict__ for o in rep.orders], "rejected": rep.rejected,
        "positions": broker.positions(), "equity": broker.equity()}, indent=2, default=float))
    return 0


def cmd_agent_run(args) -> int:
    from tradebot.agent.collectors.feeds import default_collectors
    from tradebot.agent.pipeline import AgentPipeline
    px = _prices(args) if args.prices else pd.DataFrame()
    pipe = AgentPipeline(SETTINGS, default_collectors(SETTINGS.agent.edgar_user_agent, SETTINGS.data_dir / "drop"),
                         prices=lambda: px, max_deep_per_run=args.max_deep)
    rep = pipe.run()
    print(json.dumps(rep.__dict__, indent=2))
    return 0


def cmd_score_ledger(args) -> int:
    from tradebot.agent.ledger import SignalLedger, ledger_metrics, score_due
    from tradebot.data.prices import load_csv_prices
    ledger = SignalLedger(SETTINGS.ledger_path)
    if args.prices:
        px = load_csv_prices(args.prices)
        new = score_due(ledger, px, as_of=px.index[-1])
        print(f"scored {len(new)} new positions")
    print(json.dumps(ledger_metrics(ledger.scores()), indent=2, default=str))
    return 0


def cmd_verify_ledger(args) -> int:
    from tradebot.agent.ledger import SignalLedger
    SignalLedger(SETTINGS.ledger_path).verify()
    print("ledger hash chain OK")
    return 0


def cmd_schedule(args) -> int:  # pragma: no cover
    from tradebot.scheduler import run_forever
    run_forever({"sweep": lambda: cmd_agent_run(args),
                 "score_ledger": lambda: cmd_score_ledger(args),
                 "refresh_exposure_map": lambda: logging.info("exposure map refresh: run tradebot.agent.exposure_map")})
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="tradebot")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--prices", help="wide CSV of closes (date, SYM1, SYM2, ...)")
        sp.add_argument("--days", type=int, default=2500)
        sp.add_argument("--seed", type=int, default=7)
        sp.add_argument("--sleeves", nargs="+", default=["trend"])

    for name, fn in [("backtest", cmd_backtest), ("paper-step", cmd_paper_step), ("agent-run", cmd_agent_run),
                     ("score-ledger", cmd_score_ledger), ("verify-ledger", cmd_verify_ledger), ("schedule", cmd_schedule)]:
        sp = sub.add_parser(name)
        common(sp)
        sp.set_defaults(fn=fn)
        if name == "paper-step":
            sp.add_argument("--equity", type=float, default=100_000)
        if name in ("agent-run", "schedule"):
            sp.add_argument("--max-deep", type=int, default=10)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
