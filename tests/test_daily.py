from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from tradebot.daily import ET, run_daily
from tradebot.data.prices import synthetic_prices
from tradebot.env import load_dotenv
from tradebot.execution.broker import AlpacaBroker, Order, PaperBroker
from tradebot.execution.state import AccountState

UNIVERSE = ["SPY", "TLT", "GLD", "USO", "UUP", "EFA"]


@pytest.fixture
def px():
    p = synthetic_prices(UNIVERSE, n_days=1300, seed=5, trend_persistence=0.97, start="2021-11-01")
    return p


def day(px, i=-1):
    return datetime.combine(px.index[i].date(), datetime.min.time()).replace(hour=16, minute=30, tzinfo=ET)


def test_local_daily_run_persists_and_trades_changes_only(settings, px):
    acct = settings.data_dir / "local.json"
    b = PaperBroker.load(acct, 100_000)
    b.mark(px.iloc[-2].to_dict())
    r1 = run_daily(settings, b, px.iloc[:-1], now=day(px, -2))
    assert r1.orders and not r1.errors and not r1.skipped
    b.save(acct)
    gross_after_1 = sum(abs(q * px.iloc[-2][s]) for s, q in b.positions().items())
    assert 0 < gross_after_1 / b.equity() <= 1.25  # margin cap -> gross <= ~1.2x

    # Same day again: refused.
    assert run_daily(settings, PaperBroker.load(acct), px.iloc[:-1], now=day(px, -2)).skipped

    # Next day: account reloaded, only small rebalancing trades.
    b2 = PaperBroker.load(acct)
    assert b2.positions() == b.positions()
    b2.mark(px.iloc[-1].to_dict())
    r2 = run_daily(settings, b2, px, now=day(px))
    turnover = sum(o["notional"] for o in r2.orders)
    assert turnover < 0.3 * gross_after_1
    st = AccountState.load(settings.data_dir / "account_state_local.json")
    assert len(st.equity_history) == 2 and st.high_water_mark >= 100_000 * 0.9
    assert r2.reconciliation == []


def test_dry_run_sends_nothing(settings, px):
    b = PaperBroker(cash=100_000)
    b.mark(px.iloc[-1].to_dict())
    r = run_daily(settings, b, px, dry_run=True, now=day(px))
    assert r.orders and b.positions() == {}
    assert not (settings.data_dir / "account_state_local.json").exists()


def test_drawdown_state_feeds_risk_layer(settings, px):
    st = AccountState(high_water_mark=130_000)  # equity 100k => -23% drawdown
    st.save(settings.data_dir / "account_state_local.json")
    b = PaperBroker(cash=100_000)
    b.mark(px.iloc[-1].to_dict())
    r = run_daily(settings, b, px, now=day(px))
    assert r.orders == [] and any("flatten" in v or "kill" in v for v in r.vetoes)
    assert (settings.data_dir / "KILL").exists()


# ---------------- Alpaca broker with a fake client (no network) ----------------

class FakeTrading:
    def __init__(self, positions, assets):
        self._positions = positions
        self.assets = assets
        self.orders = []
        self.cancelled = False

    def get_account(self):
        return SimpleNamespace(equity="100000", last_equity="99000", trading_blocked=False, account_blocked=False)

    def get_all_positions(self):
        return [SimpleNamespace(symbol=s, qty=str(abs(q)), side="PositionSide.SHORT" if q < 0 else "PositionSide.LONG")
                for s, q in self._positions.items()]

    def cancel_orders(self):
        self.cancelled = True

    def get_asset(self, s):
        return self.assets[s]

    def submit_order(self, req):
        self.orders.append(req)
        return SimpleNamespace(id=f"o{len(self.orders)}")


ASSETS = {"SPY": SimpleNamespace(fractionable=True, shortable=True),
          "UUP": SimpleNamespace(fractionable=False, shortable=True),
          "XYZ": SimpleNamespace(fractionable=True, shortable=False)}


def test_alpaca_positions_signs_and_equity():
    b = AlpacaBroker(client=FakeTrading({"SPY": 10.5, "UUP": -20}, ASSETS))
    assert b.positions() == {"SPY": 10.5, "UUP": -20.0}
    assert b.equity() == 100_000 and b.last_equity() == 99_000


@pytest.mark.parametrize("pos,sym,delta,expected", [
    ({}, "SPY", 3.7, [3.7]),                 # fractional long
    ({}, "UUP", 3.7, [3.0]),                 # non-fractionable: whole shares
    ({}, "SPY", -3.7, [-3.0]),               # shorts: whole shares
    ({"SPY": 5.5}, "SPY", -9.0, [-5.5]),     # crossing: close only; next run opens the short
    ({"UUP": -4}, "UUP", 10.2, [4.0]),       # crossing short -> long: cover only
    ({"XYZ": 3.0}, "XYZ", -5.0, [-3.0]),     # not shortable: go flat, no error
    ({}, "XYZ", -2.0, []),
    ({"SPY": 5.5}, "SPY", -5.5, [-5.5]),     # close fully
])
def test_alpaca_order_planning(pos, sym, delta, expected):
    b = AlpacaBroker(client=FakeTrading(pos, ASSETS))
    assert b.plan_qtys(sym, delta) == pytest.approx(expected)


def test_alpaca_unshortable_is_noted():
    b = AlpacaBroker(client=FakeTrading({}, ASSETS))
    assert b.plan_qtys("XYZ", -2) == []
    assert any("not shortable" in n for n in b.notes)


def test_alpaca_submit_and_prepare():
    fake = FakeTrading({"SPY": 5.5}, ASSETS)
    b = AlpacaBroker(client=fake)
    b.prepare()
    assert fake.cancelled
    b.submit(Order("SPY", -9.0, 500.0, 4500.0))
    sides = [(str(o.side), o.qty) for o in fake.orders]
    assert [(s.split(".")[-1].lower(), q) for s, q in sides] == [("sell", 5.5)]  # close only
    assert b._pos["SPY"] == pytest.approx(0.0)


def test_dotenv_does_not_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nTB_TEST_A=from_file\nexport TB_TEST_B='quoted'\n")
    monkeypatch.setenv("TB_TEST_A", "from_env")
    monkeypatch.delenv("TB_TEST_B", raising=False)
    assert load_dotenv(f) == ["TB_TEST_B"]
    import os
    assert os.environ["TB_TEST_A"] == "from_env" and os.environ["TB_TEST_B"] == "quoted"
    monkeypatch.delenv("TB_TEST_B")


def test_holdings_outside_universe_are_sold(settings, px):
    b = PaperBroker(cash=90_000, _pos={"HYG": 100.0, "XLK": 20.0})
    marks = pd.Series({"HYG": 80.0, "XLK": 250.0})
    b.mark({**px.iloc[-1].to_dict(), **marks.to_dict()})
    r = run_daily(settings, b, px, now=day(px), mark_prices=marks)
    sold = {o["symbol"]: o["qty"] for o in r.orders if o["symbol"] in ("HYG", "XLK")}
    assert sold == {"HYG": -100.0, "XLK": -20.0}
    assert "HYG" not in b.positions() and "XLK" not in b.positions()


def test_unpriced_holding_is_left_and_noted(settings, px):
    b = PaperBroker(cash=100_000, _pos={"ZZZ": 5.0})
    b.mark(px.iloc[-1].to_dict())
    r = run_daily(settings, b, px, dry_run=True, now=day(px))
    assert "ZZZ" not in {o["symbol"] for o in r.orders}
    assert any("ZZZ" in n for n in r.notes)


def test_same_day_flag_applies_to_afternoon_run(settings, px):
    from tradebot.agent.ledger import SignalLedger
    run_at = day(px)  # 16:30 New York time
    led = SignalLedger(settings.ledger_path)
    morning = (pd.Timestamp(run_at).tz_convert("UTC") - pd.Timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
    led.append_signal({"signal_id": "sig_2026-01-01_a", "created_at": morning, "positions": [],
                       "risk_flags": [{"symbol": "SPY", "flag": "binary_regulatory_event",
                                       "until": (pd.Timestamp(run_at) + pd.Timedelta(days=3)).date().isoformat()}]})
    b = PaperBroker(cash=100_000)
    b.mark(px.iloc[-1].to_dict())
    r = run_daily(settings, b, px, now=run_at, dry_run=True)
    assert "SPY" not in {o["symbol"] for o in r.orders}
    assert any("SPY" in v for v in r.vetoes)
