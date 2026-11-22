"""Backtest statistics that guard against overfitting: deflated Sharpe ratio
(Bailey & Lopez de Prado), probability of backtest overfitting via CSCV,
walk-forward and purged k-fold splits, and a trial ledger that counts every
configuration ever tried.
"""
from __future__ import annotations

import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from tradebot.data.prices import TRADING_DAYS

_N = NormalDist()
EULER_GAMMA = 0.5772156649


def norm_cdf(x: float) -> float:
    return _N.cdf(x)


def norm_ppf(p: float) -> float:
    return _N.inv_cdf(p)


# ---------------- basic stats ----------------

def sharpe(r: pd.Series, periods: int = TRADING_DAYS) -> float:
    r = pd.Series(r).dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + pd.Series(r).fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def summary(r: pd.Series) -> dict:
    r = pd.Series(r).dropna()
    years = len(r) / TRADING_DAYS
    total = float((1 + r).prod())
    return {
        "cagr": total ** (1 / years) - 1 if years > 0 else float("nan"),
        "vol": float(r.std() * math.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "skew": float(r.skew()),
        "kurtosis": float(r.kurt() + 3),
        "days": len(r),
    }


# ---------------- deflation ----------------

def expected_max_sharpe_z(n_trials: int) -> float:
    """E[max of n iid standard normals] (approximation used in the DSR paper)."""
    if n_trials <= 1:
        return 0.0
    return (1 - EULER_GAMMA) * norm_ppf(1 - 1 / n_trials) + EULER_GAMMA * norm_ppf(1 - 1 / (n_trials * math.e))


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n_obs: int, skew: float = 0.0,
                               kurtosis: float = 3.0) -> float:
    """PSR with per-period (not annualised) Sharpe ratios."""
    denom = math.sqrt(max(1 - skew * sr + (kurtosis - 1) / 4 * sr ** 2, 1e-12))
    return norm_cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / denom)


def deflated_sharpe_ratio(r: pd.Series, n_trials: int, trial_sharpes_annual: list[float] | None = None) -> dict:
    """Probability the true Sharpe is > 0 after accounting for `n_trials`
    configurations tried. Variance of trial Sharpes defaults to a conservative
    0.5^2 (annualised) when not supplied."""
    r = pd.Series(r).dropna()
    sr = r.mean() / r.std(ddof=1)
    if trial_sharpes_annual and len(trial_sharpes_annual) > 1:
        var_sr = float(np.var(np.asarray(trial_sharpes_annual) / math.sqrt(TRADING_DAYS), ddof=1))
    else:
        var_sr = (0.5 / math.sqrt(TRADING_DAYS)) ** 2
    sr0 = math.sqrt(var_sr) * expected_max_sharpe_z(n_trials)
    dsr = probabilistic_sharpe_ratio(sr, sr0, len(r), float(r.skew()), float(r.kurt() + 3))
    return {"sharpe_annual": sr * math.sqrt(TRADING_DAYS), "sr0_annual": sr0 * math.sqrt(TRADING_DAYS),
            "dsr": dsr, "n_trials": n_trials}


def pbo_cscv(perf: pd.DataFrame, n_splits: int = 16) -> float:
    """Probability of backtest overfitting via combinatorially symmetric
    cross-validation. `perf`: T x N returns for N configurations."""
    m = perf.dropna().values
    t = (len(m) // n_splits) * n_splits
    blocks = np.array_split(m[:t], n_splits)
    logits = []
    for train_idx in itertools.combinations(range(n_splits), n_splits // 2):
        test_idx = [i for i in range(n_splits) if i not in train_idx]
        train = np.vstack([blocks[i] for i in train_idx])
        test = np.vstack([blocks[i] for i in test_idx])
        sr_tr = train.mean(0) / (train.std(0) + 1e-12)
        sr_te = test.mean(0) / (test.std(0) + 1e-12)
        best = int(np.argmax(sr_tr))
        rank = (sr_te < sr_te[best]).sum() + 0.5  # relative rank of IS-best in OOS
        w = rank / (len(sr_te) + 1)
        logits.append(math.log(w / (1 - w)))
    return float(np.mean(np.array(logits) <= 0))


# ---------------- splits ----------------

def walk_forward_splits(n: int, train: int, test: int, expanding: bool = True):
    """Yield (train_idx, test_idx) arrays moving forward through time."""
    start = 0
    while start + train + test <= n:
        tr_start = 0 if expanding else start
        yield np.arange(tr_start, start + train), np.arange(start + train, start + train + test)
        start += test


def purged_kfold(n: int, k: int = 5, horizon: int = 10, embargo: int = 5):
    """K-fold where training rows whose labels overlap the test fold (within
    `horizon`) are purged, plus an embargo after the test fold."""
    folds = np.array_split(np.arange(n), k)
    for f in folds:
        lo, hi = f[0], f[-1]
        mask = np.ones(n, dtype=bool)
        mask[max(0, lo - horizon): min(n, hi + 1 + embargo)] = False
        yield np.where(mask)[0], f


# ---------------- trial ledger ----------------

class TrialLedger:
    """Every backtest configuration ever run, so deflation uses the real N."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, strategy: str, params: dict, stats: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "strategy": strategy,
                                "params": params, "stats": stats}, default=float) + "\n")

    def trials(self, strategy: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        rows = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [r for r in rows if strategy is None or r["strategy"] == strategy]

    def n_trials(self, strategy: str | None = None) -> int:
        return max(len(self.trials(strategy)), 1)

    def sharpes(self, strategy: str | None = None) -> list[float]:
        return [r["stats"].get("sharpe") for r in self.trials(strategy) if r["stats"].get("sharpe") is not None]
