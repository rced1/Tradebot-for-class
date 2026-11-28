"""Append-only, hash-chained signal ledger + scorer.

Every record stores sha256(prev_hash + canonical_json(payload)). Editing or
deleting any past line breaks the chain, which `verify()` detects. Scores are
appended as separate records - signals are never mutated.

Scoring uses prices passed in by the caller from a source independent of the
agent (e.g. the engine's own price store), never anything the agent supplied.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

GENESIS = "0" * 64


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class LedgerIntegrityError(RuntimeError):
    pass


class SignalLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    # ---------- write ----------
    def _last_hash(self) -> str:
        last = GENESIS
        for rec in self._raw():
            last = rec["hash"]
        return last

    def _append(self, kind: str, payload: dict) -> dict:
        prev = self._last_hash()
        rec = {
            "kind": kind,
            "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "payload": payload,
            "prev_hash": prev,
        }
        rec["hash"] = hashlib.sha256((prev + _canon({k: rec[k] for k in ("kind", "recorded_at", "payload")})).encode()).hexdigest()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(_canon(rec) + "\n")
        return rec

    def append_signal(self, signal: dict, status: str = "accepted") -> dict:
        """status: accepted | held_for_review | rejected (rejections are logged too,
        so the trial count stays honest)."""
        if any(s["signal_id"] == signal.get("signal_id") for s in self.signals(include_all=True)):
            raise ValueError(f"duplicate signal_id {signal.get('signal_id')}")
        return self._append("signal", {"status": status, "signal": signal})

    def append_score(self, score: dict) -> dict:
        return self._append("score", score)

    def append_event(self, kind: str, payload: dict) -> dict:
        """Triage logs, review decisions, prompt-version changes."""
        return self._append(kind, payload)

    # ---------- read ----------
    def _raw(self) -> Iterator[dict]:
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def verify(self) -> bool:
        prev = GENESIS
        for i, rec in enumerate(self._raw()):
            if rec["prev_hash"] != prev:
                raise LedgerIntegrityError(f"chain broken at line {i + 1}")
            h = hashlib.sha256((prev + _canon({k: rec[k] for k in ("kind", "recorded_at", "payload")})).encode()).hexdigest()
            if h != rec["hash"]:
                raise LedgerIntegrityError(f"hash mismatch at line {i + 1}")
            prev = h
        return True

    def records(self, kind: str | None = None) -> list[dict]:
        return [r for r in self._raw() if kind is None or r["kind"] == kind]

    def signals(self, include_all: bool = False) -> list[dict]:
        out = []
        for r in self.records("signal"):
            if include_all or r["payload"]["status"] == "accepted":
                out.append(r["payload"]["signal"])
        return out

    def scores(self) -> list[dict]:
        return [r["payload"] for r in self.records("score")]

    def active_risk_flags(self, as_of) -> list[dict]:
        """Mode 1: flags whose window covers `as_of` (from signal creation to
        the end of the `until` day)."""
        now = naive(as_of)
        flags = []
        for s in self.signals():
            for f in s.get("risk_flags", []):
                if naive(s["created_at"]) <= now < naive(f["until"]).normalize() + pd.Timedelta(days=1):
                    flags.append({**f, "signal_id": s["signal_id"]})
        return flags


def naive(ts) -> pd.Timestamp:
    """Timestamp in UTC without tzinfo, so mixed inputs compare cleanly."""
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


# ======================= scoring =======================

@dataclass
class PositionScore:
    signal_id: str
    symbol: str
    event_type: str
    prompt_version: str
    model: str
    created_at: str
    conviction: float
    direction: int
    excess_return: float      # signed by direction, net of cost
    pre_signal_share: float   # share of the total move that happened before the signal
    hit: bool


def _price_at(px: pd.Series, ts: pd.Timestamp, side: str = "after") -> float:
    s = px.dropna()
    if side == "after":
        s = s[s.index >= ts]
        return float(s.iloc[0]) if len(s) else math.nan
    s = s[s.index <= ts]
    return float(s.iloc[-1]) if len(s) else math.nan


def score_due(ledger: SignalLedger, prices: pd.DataFrame, as_of: pd.Timestamp,
              cost_bps: float = 10.0) -> list[PositionScore]:
    """Score every accepted signal position whose horizon has passed and that
    hasn't been scored yet. Excess return = position return minus its sector
    ETF return, from entry-window start to start + horizon (business days)."""
    as_of = naive(as_of)
    done = {(s["signal_id"], s["symbol"]) for s in ledger.scores()}
    out = []
    for sig in ledger.signals():
        event_time = naive(sig["event"]["event_time"])
        created = naive(sig["created_at"])
        for p in sig["positions"]:
            if (sig["signal_id"], p["symbol"]) in done:
                continue
            entry = max(naive(p["entry_window"]["start"]).normalize(), created.normalize())
            exit_ = entry + pd.offsets.BDay(p["horizon_days"])
            if exit_ > as_of or p["symbol"] not in prices or p["sector_etf"] not in prices:
                continue
            sym, etf = prices[p["symbol"]], prices[p["sector_etf"]]
            r_sym = _price_at(sym, exit_, "before") / _price_at(sym, entry) - 1
            r_etf = _price_at(etf, exit_, "before") / _price_at(etf, entry) - 1
            direction = 1 if p["action"] in ("long", "defined_risk_long") else -1
            excess = direction * (r_sym - r_etf) - cost_bps / 1e4

            # Move before the signal: event_time -> signal creation.
            pre_sym = _price_at(sym, created, "before") / _price_at(sym, event_time, "before") - 1
            pre_etf = _price_at(etf, created, "before") / _price_at(etf, event_time, "before") - 1
            pre = direction * (pre_sym - pre_etf)
            post = direction * (r_sym - r_etf)
            total = abs(pre) + abs(post)
            pre_share = abs(pre) / total if total > 0 and not math.isnan(total) else 0.0

            ps = PositionScore(sig["signal_id"], p["symbol"], sig["event"]["type"], sig["prompt_version"],
                               sig["model"], sig["created_at"], p["conviction"], direction,
                               excess, pre_share, excess > 0)
            ledger.append_score(ps.__dict__)
            out.append(ps)
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return math.nan
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def ledger_metrics(scores: list[dict], n_prompt_versions: int | None = None) -> dict:
    """The 'What to measure' table plus the Mode 3 promotion gates."""
    if not scores:
        return {"n": 0}
    df = pd.DataFrame(scores).sort_values("created_at")
    n = len(df)
    ex = df["excess_return"].astype(float)
    mean, sd = ex.mean(), ex.std(ddof=1) if n > 1 else math.nan
    t = mean / (sd / math.sqrt(n)) if n > 1 and sd > 0 else math.nan
    trials = n_prompt_versions or max(df["prompt_version"].nunique(), 1)
    # Deflate the t-stat for multiple prompt versions tried (Bonferroni-style
    # bump of the hurdle: expected max of `trials` std normals).
    from tradebot.backtest.stats import expected_max_sharpe_z
    t_hurdle = 2.0 + expected_max_sharpe_z(trials)

    ic = _spearman(df["conviction"].values, ex.values)
    half = n // 2
    ic1 = _spearman(df["conviction"].values[:half], ex.values[:half])
    ic2 = _spearman(df["conviction"].values[half:], ex.values[half:])
    brier = float(((df["conviction"] - df["hit"].astype(float)) ** 2).mean())
    span_days = (pd.Timestamp(df["created_at"].iloc[-1]) - pd.Timestamp(df["created_at"].iloc[0])).days
    by_type = df.groupby("event_type")["hit"].agg(["mean", "count"]).rename(columns={"mean": "hit_rate"})

    gates = {
        "six_months_and_100_theses": span_days >= 182 and df["signal_id"].nunique() >= 100,
        "net_excess_positive_t_ge_hurdle": bool(mean > 0 and not math.isnan(t) and t >= t_hurdle),
        "ic_positive_both_halves": bool((ic1 or 0) > 0 and (ic2 or 0) > 0),
        "pre_signal_share_below_half": bool(df["pre_signal_share"].mean() < 0.5),
    }
    return {
        "n": n,
        "n_theses": int(df["signal_id"].nunique()),
        "span_days": span_days,
        "mean_excess_return": float(mean),
        "t_stat": float(t),
        "t_hurdle_deflated": float(t_hurdle),
        "prompt_versions": int(trials),
        "information_coefficient": ic,
        "ic_first_half": ic1,
        "ic_second_half": ic2,
        "brier": brier,
        "pre_signal_share": float(df["pre_signal_share"].mean()),
        "hit_rate_by_event_type": by_type.to_dict(orient="index"),
        "promotion_gates": gates,
        "promotable": all(gates.values()),
    }
