import pandas as pd
import pytest

from tradebot.config import RiskLimits
from tradebot.execution.broker import ApprovalQueue, Executor, PaperBroker
from tradebot.risk.manager import KillSwitch, RiskManager, RiskState, drawdown_multiplier


def _state(**kw):
    base = dict(equity=100_000, high_water_mark=100_000, day_pnl=0.0, expected_daily_vol=0.0075,
                as_of=pd.Timestamp("2026-11-23"))
    base.update(kw)
    return RiskState(**base)


@pytest.fixture
def rm(tmp_path):
    return RiskManager(RiskLimits(), KillSwitch(tmp_path / "KILL"))


T = pd.Series({"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.2, "E": 0.2, "F": 0.2})
V = pd.Series(0.2, index=T.index)
Z = T * 0


def test_ladder():
    L = RiskLimits().drawdown_ladder
    assert drawdown_multiplier(-0.05, L) == 1.0
    assert drawdown_multiplier(-0.12, L) == 0.75
    assert drawdown_multiplier(-0.16, L) == 0.5
    assert drawdown_multiplier(-0.21, L) == 0.0


def test_flatten_trips_kill_switch(rm):
    d = rm.check(T, T, V, _state(equity=79_000))
    assert d.kill_switch and (d.targets == 0).all()
    assert rm.kill.tripped
    # stays tripped even after recovery until a human removes the file
    assert rm.check(T, Z, V, _state()).kill_switch


def test_drawdown_cut(rm):
    d = rm.check(T, Z, V, _state(equity=88_000))
    assert d.targets["A"] == pytest.approx(0.15)


def test_daily_loss_reduce_only(rm):
    cur = pd.Series({"A": 0.1, "B": 0.3, "C": 0.2, "D": 0.2, "E": 0.2, "F": -0.1})
    d = rm.check(T, cur, V, _state(day_pnl=-3_000))
    assert d.halted
    assert d.targets["A"] <= 0.1      # can't increase (later caps may still shrink)
    assert 0 < d.targets["B"] <= 0.2  # can reduce
    assert d.targets["F"] == 0.0      # opposite-side target: close, never flip


def test_single_instrument_cap(rm):
    t = pd.Series({"A": 1.0, "B": 0.1, "C": 0.1, "D": 0.1, "E": 0.1, "F": 0.1})
    d = rm.check(t, Z, V, _state())
    risk = d.targets.abs() * V
    assert (risk / risk.sum()).max() <= 0.2 + 1e-6


def test_binary_flag_blocks_event_stock(rm):
    ev = pd.Series({"A": 0.04})
    flags = [{"symbol": "A", "flag": "binary_regulatory_event", "until": "2026-12-22"}]
    d = rm.check(T, Z, V, _state(risk_flags=flags), event_targets=ev)
    assert d.targets["A"] == 0.0
    assert any("defined-risk" in v for v in d.vetoes)


def test_event_caps(rm):
    t = pd.Series({"A": 0.10, "B": 0.5, "C": 0.5, "D": 0.5, "E": 0.5, "F": 0.5})
    d = rm.check(t, Z, V, _state(), event_targets=pd.Series({"A": 0.10}))
    assert d.targets["A"] <= 0.05 + 1e-9


def test_margin_cap(rm):
    d = rm.check(T * 3, Z, V, _state(margin_rates={s: 0.1 for s in T.index}))
    margin = (d.targets.abs() * 0.1).sum()
    assert margin <= 0.30 + 1e-9


def test_stale_symbols_frozen(rm):
    d = rm.check(T, Z, V, _state(stale_symbols=["A"]))
    assert d.targets["A"] == 0.0


def test_crypto_venue_cap(rm):
    t = pd.Series({"BTC_a": 0.1, "ETH_a": 0.1, "BTC_b": 0.05, "BTC_c": 0.05, "X": 0.5, "Y": 0.5})
    venues = {"BTC_a": "ex1", "ETH_a": "ex1", "BTC_b": "ex2", "BTC_c": "ex3"}
    d = rm.check(t, t * 0, pd.Series(0.5, index=t.index), _state(crypto_venues=venues))
    crypto = d.targets[list(venues)].abs()
    assert crypto[["BTC_a", "ETH_a"]].sum() / crypto.sum() <= 1 / 3 + 1e-6


def test_executor_paper_and_fat_finger(rm, tmp_path):
    broker = PaperBroker(cash=100_000)
    prices = pd.Series({s: 100.0 for s in T.index})
    broker.mark(prices.to_dict())
    d = rm.check(T, Z, V, _state())
    rep = Executor(broker).execute(d, prices, expected_trade_weights=d.targets)
    assert len(rep.fills) == len(T) and not rep.rejected
    # A units bug: risk layer expected a tiny trade, the order is large -> rejected
    broker2 = PaperBroker(cash=100_000)
    broker2.mark(prices.to_dict())
    rep2 = Executor(broker2).execute(d, prices, expected_trade_weights=d.targets / 100)
    assert len(rep2.rejected) == len(T) and not rep2.fills


def test_event_trades_need_approval(rm, tmp_path):
    broker = PaperBroker(cash=100_000)
    prices = pd.Series({s: 100.0 for s in T.index})
    broker.mark(prices.to_dict())
    d = rm.check(T, Z, V, _state())
    q = ApprovalQueue(tmp_path / "approvals.jsonl")
    rep = Executor(broker, approvals=q).execute(d, prices, event_symbols={"A"}, expected_trade_weights=d.targets)
    assert [o.symbol for o in rep.awaiting_approval] == ["A"]
    assert "A" not in broker.positions()
    assert len(q.pending()) == 1
