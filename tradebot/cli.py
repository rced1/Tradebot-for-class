"""Command line entry point: `python -m tradebot <command>`.

  backtest       run the quant sleeves on CSV or synthetic prices; logs the trial
  daily-run      one daily cycle: Alpaca prices -> forecasts -> risk -> paper orders
  alpaca-check   verify Alpaca keys, paper account and data access (no orders)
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


def _broker(args):
    from tradebot.execution.broker import AlpacaBroker, PaperBroker
    if args.broker == "alpaca":
        return AlpacaBroker()
    b = PaperBroker.load(SETTINGS.data_dir / "local_paper_account.json", starting_cash=args.equity)
    return b


def cmd_daily_run(args) -> int:
    from tradebot.daily import run_daily
    P = SETTINGS.paper
    if args.prices:
        from tradebot.data.prices import load_csv_prices
        px = load_csv_prices(args.prices)
    else:
        from tradebot.data.alpaca_data import fetch_daily_closes, save_cache
        px = fetch_daily_closes(list(P.universe), years=P.history_years)
        save_cache(px, SETTINGS.data_dir / "prices.csv")
    broker = _broker(args)
    if broker.name == "local":
        broker.mark(px.ffill().iloc[-1].to_dict())
    # Holdings outside the universe: fetch a recent price so they can be sold.
    mark = None
    extra = sorted(set(broker.positions()) - set(px.columns))
    if extra and not args.prices:
        from tradebot.data.alpaca_data import fetch_daily_closes
        mark = fetch_daily_closes(extra, years=0.05).ffill().iloc[-1]
    res = run_daily(SETTINGS, broker, px, dry_run=args.dry_run, force=args.force, mark_prices=mark)
    if broker.name == "local" and not args.dry_run and not res.skipped:
        broker.save(SETTINGS.data_dir / "local_paper_account.json")
    print(json.dumps(res.__dict__, indent=2, default=float))
    return 1 if res.errors else 0


def cmd_alpaca_check(args) -> int:
    """Connectivity check: keys, account, and a small price download. Places no orders."""
    from tradebot.data.alpaca_data import fetch_daily_closes
    from tradebot.execution.broker import AlpacaBroker
    b = AlpacaBroker()
    a = b.account()
    print(json.dumps({
        "endpoint": "LIVE" if b.live else "paper",
        "status": str(a.status), "equity": float(a.equity), "cash": float(a.cash),
        "buying_power": float(a.buying_power), "shorting_enabled": a.shorting_enabled,
        "trading_blocked": a.trading_blocked, "positions": b.positions(),
        "market_open": bool(b.client.get_clock().is_open),
    }, indent=2, default=str))
    px = fetch_daily_closes(list(SETTINGS.paper.universe), years=0.05)
    print(f"price data: {px.shape[1]} symbols, last bar {px.index[-1].date() if len(px) else None}")
    print(px.tail(3).round(2).to_string())
    return 0


def _price_provider(args):
    """Prices for the agent's tools and the scorer: a CSV if given, else Alpaca
    (fetching symbols on demand) when keys are configured."""
    if args.prices:
        from tradebot.data.prices import load_csv_prices
        px = load_csv_prices(args.prices)
        return lambda symbols=None: px
    import os
    if os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID"):
        from tradebot.data.alpaca_data import AlpacaPriceProvider
        return AlpacaPriceProvider(SETTINGS.data_dir / "prices.csv")
    return lambda symbols=None: pd.DataFrame()


def cmd_agent_run(args) -> int:
    import os
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("ANTHROPIC_PROFILE")):
        print("agent-run skipped: no Claude API credentials (set ANTHROPIC_API_KEY in .env)")
        return 0
    from tradebot.agent.collectors.feeds import default_collectors
    from tradebot.agent.pipeline import AgentPipeline
    pipe = AgentPipeline(SETTINGS, default_collectors(SETTINGS.agent.edgar_user_agent, SETTINGS.data_dir / "drop"),
                         prices=_price_provider(args), max_deep_per_run=args.max_deep)
    rep = pipe.retry_failed() if getattr(args, "retry_failed", False) else pipe.run()
    out = dict(rep.__dict__, api_spend_today_usd=round(pipe.llm.budget.used, 4))
    print(json.dumps(out, indent=2))
    return 0


def cmd_score_ledger(args) -> int:
    from tradebot.agent.ledger import SignalLedger, ledger_metrics, score_due
    from tradebot.data.prices import load_csv_prices
    ledger = SignalLedger(SETTINGS.ledger_path)
    syms = sorted({x for s in ledger.signals() for p in s["positions"] for x in (p["symbol"], p["sector_etf"])})
    if syms:
        px = load_csv_prices(args.prices) if args.prices else _price_provider(args)(syms)
        if not px.empty:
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
    from tradebot.env import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(prog="tradebot")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--prices", help="wide CSV of closes (date, SYM1, SYM2, ...)")
        sp.add_argument("--days", type=int, default=2500)
        sp.add_argument("--seed", type=int, default=7)
        sp.add_argument("--sleeves", nargs="+", default=["trend"])

    for name, fn in [("backtest", cmd_backtest), ("daily-run", cmd_daily_run), ("alpaca-check", cmd_alpaca_check), ("agent-run", cmd_agent_run),
                     ("score-ledger", cmd_score_ledger), ("verify-ledger", cmd_verify_ledger), ("schedule", cmd_schedule)]:
        sp = sub.add_parser(name)
        common(sp)
        sp.set_defaults(fn=fn)
        if name == "daily-run":
            sp.add_argument("--broker", choices=["alpaca", "local"], default="alpaca")
            sp.add_argument("--equity", type=float, default=100_000, help="starting cash for the local paper broker")
            sp.add_argument("--dry-run", action="store_true", help="compute and print orders without sending them")
            sp.add_argument("--force", action="store_true", help="run even if already run today")
        if name in ("agent-run", "schedule"):
            sp.add_argument("--max-deep", type=int, default=None, help="deep analyses per sweep (default from config)")
            sp.add_argument("--retry-failed", action="store_true",
                            help="no collection: re-run deep analysis on the last day's material items that never finished")
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
