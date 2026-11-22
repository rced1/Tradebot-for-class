import numpy as np
import pandas as pd
import pytest

from tradebot.backtest.engine import run_backtest
from tradebot.backtest.stats import (deflated_sharpe_ratio, expected_max_sharpe_z, pbo_cscv, purged_kfold,
                                     walk_forward_splits)
from tradebot.data.prices import synthetic_prices
from tradebot.portfolio.construction import apply_buffer, expected_growth, half_kelly_vol
from tradebot.sleeves.carry import CarrySleeve
from tradebot.sleeves.crypto_carry import CryptoCarrySleeve
from tradebot.sleeves.mean_rev import MeanReversionSleeve
from tradebot.sleeves.momentum_quality import MomentumQualitySleeve
from tradebot.sleeves.trend import TrendSleeve


@pytest.fixture(scope="module")
def px():
    return synthetic_prices([f"S{i}" for i in range(6)], n_days=1200, seed=3)


def test_trend_capped_and_directional():
    idx = pd.bdate_range("2020-01-01", periods=600)
    up = pd.Series(np.linspace(100, 200, 600), idx) * (1 + 0.01 * np.sin(np.arange(600)))
    down = pd.Series(np.linspace(200, 100, 600), idx) * (1 + 0.01 * np.cos(np.arange(600)))
    fc = TrendSleeve().forecasts(pd.DataFrame({"UP": up, "DN": down}))
    assert fc.abs().max().max() <= 20 + 1e-9
    assert fc["UP"].iloc[-1] > 5 and fc["DN"].iloc[-1] < -5


@pytest.mark.parametrize("sleeve", [TrendSleeve(), MomentumQualitySleeve(),
                                    MeanReversionSleeve([("S0", "S1")])])
def test_no_lookahead(px, sleeve):
    """Changing future prices must not change past forecasts."""
    cut = 900
    base = sleeve.forecasts(px)
    shocked = px.copy()
    shocked.iloc[cut:] *= 1.5
    after = sleeve.forecasts(shocked)
    # scale_and_cap uses a rolling window of past |raw| only, so the past is unchanged
    pd.testing.assert_frame_equal(base.iloc[:cut - 1], after.iloc[:cut - 1])


def test_carry_sign(px):
    carry = pd.DataFrame(0.05, index=px.index, columns=px.columns)
    carry["S1"] = -0.05
    fc = CarrySleeve().forecasts(px, carry_annual=carry)
    assert fc["S0"].iloc[-1] > 0 > fc["S1"].iloc[-1]


def test_crypto_carry_hurdle_and_hysteresis():
    idx = pd.bdate_range("2024-01-01", periods=6)
    basis = pd.DataFrame({"BTC": [0.05, 0.10, 0.08, 0.075, 0.05, 0.12]}, idx)
    fc = CryptoCarrySleeve().forecasts(pd.DataFrame(index=idx), basis_annual=basis, tbill_annual=0.04)
    # on when basis > 9%, stays on until < 7%; shifted one day (trade next day)
    assert fc["BTC"].tolist() == [0, 0, 10, 10, 10, 0]


def test_random_walk_trend_has_no_edge():
    sharpes = []
    for seed in range(4):
        p = synthetic_prices([f"S{i}" for i in range(8)], n_days=2000, seed=seed, drift=0.0)
        sharpes.append(run_backtest(p, {"trend": TrendSleeve()}, apply_ladder=False).stats["sharpe"])
    assert abs(np.mean(sharpes)) < 0.6


def test_backtest_vol_near_target():
    p = synthetic_prices([f"S{i}" for i in range(10)], n_days=2000, seed=11, trend_persistence=0.97)
    res = run_backtest(p, {"trend": TrendSleeve()}, apply_ladder=False)
    assert 0.06 < res.stats["vol"] < 0.20
    assert res.costs.sum() > 0


def test_deflation_penalises_more_trials():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 1500))
    one = deflated_sharpe_ratio(r, 1)["dsr"]
    many = deflated_sharpe_ratio(r, 100)["dsr"]
    assert many < one
    assert expected_max_sharpe_z(1) == 0 and expected_max_sharpe_z(100) > 2


def test_pbo_noise_is_high():
    noise = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (800, 20)))
    assert pbo_cscv(noise, n_splits=8) > 0.3


def test_splits_do_not_leak():
    for tr, te in walk_forward_splits(1000, 500, 100):
        assert tr.max() < te.min()
    for tr, te in purged_kfold(1000, k=5, horizon=10, embargo=5):
        assert not set(tr) & set(range(te[0] - 10, te[-1] + 6))


def test_kelly_and_buffer():
    assert half_kelly_vol(1.0) == pytest.approx(0.25)
    assert expected_growth(1.0, 1.0) == pytest.approx(0.5)            # SR^2/2 at full Kelly
    assert expected_growth(1.0, 0.5) == pytest.approx(0.375)          # half-Kelly keeps 3/4 of growth
    t = pd.Series({"A": 1.0, "B": 0.0})
    held = apply_buffer(t, pd.Series({"A": 0.95, "B": 0.0}))
    assert held["A"] == 0.95  # inside buffer: no trade
    held = apply_buffer(t, pd.Series({"A": 0.5, "B": 0.0}))
    assert held["A"] == pytest.approx(0.9)  # trade to buffer edge
