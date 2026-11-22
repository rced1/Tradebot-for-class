"""Independent risk layer. Can veto or shrink any target from any sleeve,
including the agent's. It reads its own inputs (equity history, prices,
ledger risk flags) and never takes instructions from the agent.

Run it as its own process in production (see `tradebot.cli risk-check`): the
executor only accepts targets that carry this layer's approval.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from tradebot.config import RiskLimits
from tradebot.data.prices import TRADING_DAYS

BINARY_FLAGS = {"binary_regulatory_event", "binary_clinical_event", "earnings_binary"}
SHRINK_FLAGS = {"investigation", "adverse_ruling", "litigation", "other"}


@dataclass
class RiskState:
    equity: float
    high_water_mark: float
    day_pnl: float
    expected_daily_vol: float           # as fraction of equity, e.g. 0.12/16
    as_of: pd.Timestamp
    stale_symbols: list[str] = field(default_factory=list)
    risk_flags: list[dict] = field(default_factory=list)   # from ledger (Mode 1)
    margin_rates: dict[str, float] = field(default_factory=dict)
    crypto_venues: dict[str, str] = field(default_factory=dict)  # symbol -> exchange

    @property
    def drawdown(self) -> float:
        return self.equity / self.high_water_mark - 1 if self.high_water_mark > 0 else 0.0


@dataclass
class RiskDecision:
    targets: pd.Series
    multiplier: float
    halted: bool
    kill_switch: bool
    vetoes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class KillSwitch:
    """A file on disk. Once tripped, only a human deleting it re-enables trading."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @property
    def tripped(self) -> bool:
        return self.path.exists()

    def trip(self, reason: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"{pd.Timestamp.now(tz='UTC')}: {reason}\n")


def drawdown_multiplier(dd: float, ladder) -> float:
    m = 1.0
    for threshold, mult in ladder:
        if dd <= threshold:
            m = mult
    return m


class RiskManager:
    def __init__(self, limits: RiskLimits, kill_switch: KillSwitch):
        self.L = limits
        self.kill = kill_switch

    def check(self, targets: pd.Series, current: pd.Series, vols: pd.Series, state: RiskState,
              event_targets: pd.Series | None = None) -> RiskDecision:
        """targets/current: weights (fraction of equity) per symbol.
        vols: annualised vol per symbol. event_targets: the Claude event
        sleeve's part of `targets` (so its own caps can be applied)."""
        L = self.L
        targets, current = targets.align(current, fill_value=0.0)
        targets = targets.copy()
        vetoes, notes = [], []

        if self.kill.tripped:
            return RiskDecision(current * 0, 0.0, True, True, ["kill switch tripped - flatten, manual review"])

        # Drawdown ladder.
        mult = drawdown_multiplier(state.drawdown, L.drawdown_ladder)
        if mult == 0.0:
            self.kill.trip(f"drawdown {state.drawdown:.1%} hit flatten level")
            return RiskDecision(current * 0, 0.0, True, True, [f"drawdown {state.drawdown:.1%}: flatten"])
        if mult < 1.0:
            notes.append(f"drawdown {state.drawdown:.1%}: risk x{mult}")
        targets *= mult

        # Daily loss halt: only risk-reducing changes allowed for the rest of the day.
        halted = state.day_pnl < -L.daily_loss_vol_multiple * state.expected_daily_vol * state.equity
        if halted:
            # Opposite sign (or flat) target -> close to zero; smaller same-sign -> take it; larger -> hold.
            same_side = (targets * current) > 0
            targets = targets.where(same_side & (targets.abs() < current.abs()), current).where(same_side, 0.0)
            vetoes.append(f"daily loss {state.day_pnl:,.0f} beyond {L.daily_loss_vol_multiple}x expected vol: reduce-only")

        # Stale data: freeze those symbols at current size; halt if widespread.
        for s in state.stale_symbols:
            if s in targets and targets[s] != current.get(s, 0.0):
                targets[s] = current.get(s, 0.0)
                vetoes.append(f"{s}: stale data, frozen")
        if len(targets) and len(state.stale_symbols) / len(targets) > 0.2:
            vetoes.append("more than 20% of instruments stale: halt")
            return RiskDecision(current.copy(), mult, True, False, vetoes, notes)

        # Mode 1 agent risk flags: block new exposure into binary events, shrink on others.
        event_targets = (event_targets if event_targets is not None else pd.Series(0.0, index=targets.index)).reindex(targets.index, fill_value=0.0)
        for f in state.risk_flags:
            s = f["symbol"]
            if s not in targets:
                continue
            if f["flag"] in BINARY_FLAGS:
                # Never naked stock into a binary event: drop the event sleeve's stock leg
                # and do not add exposure from other sleeves.
                if event_targets[s] != 0:
                    targets[s] -= event_targets[s]
                    event_targets[s] = 0.0
                    vetoes.append(f"{s}: event sleeve stock into binary event vetoed (defined-risk options only)")
                if abs(targets[s]) > abs(current.get(s, 0.0)):
                    targets[s] = current.get(s, 0.0) if targets[s] * current.get(s, 0.0) > 0 else 0.0
                    vetoes.append(f"{s}: {f['flag']} until {f['until']}, no new exposure")
            elif f["flag"] in SHRINK_FLAGS:
                targets[s] *= 0.5
                notes.append(f"{s}: {f['flag']} flag, position halved")

        # Event sleeve caps.
        targets = self._event_caps(targets, event_targets, vols, state, vetoes)

        # Single-instrument risk <= 20% of total risk.
        targets = self._cap_single_risk(targets, vols, notes)

        # Margin-to-equity.
        margin = sum(abs(w) * state.margin_rates.get(s, 0.10) for s, w in targets.items())
        if margin > L.max_margin_to_equity:
            k = L.max_margin_to_equity / margin
            targets *= k
            notes.append(f"margin/equity {margin:.0%} > {L.max_margin_to_equity:.0%}: scaled x{k:.2f}")

        # Crypto: <= 1/3 of the crypto sleeve on any one exchange.
        if state.crypto_venues:
            targets = self._cap_venues(targets, state.crypto_venues, vetoes)

        return RiskDecision(targets, mult, halted, False, vetoes, notes)

    # ----- helpers -----
    def _event_caps(self, targets, event_targets, vols, state, vetoes):
        L = self.L
        ev = event_targets[event_targets != 0]
        if ev.empty:
            return targets
        if len(ev) > L.event_max_open_theses:
            keep = ev.abs().sort_values(ascending=False).index[: L.event_max_open_theses]
            for s in ev.index.difference(keep):
                targets[s] -= ev[s]
                vetoes.append(f"{s}: event sleeve over {L.event_max_open_theses} open theses")
            ev = ev[keep]
        for s, w in ev.items():
            # Stop at ~2 sigma over a 10-day hold -> loss at stop <= 1% of equity.
            stop = max(2 * vols.get(s, 0.3) * math.sqrt(10 / TRADING_DAYS), 0.02)
            cap = min(L.event_max_single_stock, L.event_max_loss_per_thesis / stop)
            if abs(w) > cap:
                targets[s] -= w - math.copysign(cap, w)
                vetoes.append(f"{s}: event position {abs(w):.1%} capped at {cap:.1%}")
        # Event sleeve <= 10% of portfolio risk.
        risk = (targets.abs() * vols.reindex(targets.index).fillna(0.3))
        total = risk.sum()
        ev_risk = risk[ev.index].sum()
        if total > 0 and ev_risk / total > L.event_max_risk_share:
            k = L.event_max_risk_share * (total - ev_risk) / (ev_risk * (1 - L.event_max_risk_share))
            for s in ev.index:
                targets[s] *= k
            vetoes.append(f"event sleeve {ev_risk / total:.0%} of risk > {L.event_max_risk_share:.0%}: scaled")
        return targets

    def _cap_single_risk(self, targets, vols, notes, iters: int = 5):
        L = self.L
        v = vols.reindex(targets.index).fillna(vols.median() if len(vols) else 0.2)
        for _ in range(iters):
            risk = targets.abs() * v
            total = risk.sum()
            if total == 0 or (n := (risk > 0).sum()) * L.max_single_instrument_risk < 1:
                break  # too few instruments for the cap to be satisfiable
            over = risk > L.max_single_instrument_risk * total
            if not over.any():
                break
            for s in risk[over].index:
                others = total - risk[s]
                allowed = L.max_single_instrument_risk * others / (1 - L.max_single_instrument_risk)
                targets[s] *= allowed / risk[s]
                notes.append(f"{s}: capped at {L.max_single_instrument_risk:.0%} of total risk")
        return targets

    def _cap_venues(self, targets, venues, vetoes):
        cap = self.L.max_crypto_venue_share
        syms = [s for s in targets.index if s in venues]
        if len({venues[s] for s in syms}) * cap < 1 - 1e-9:
            # Not enough venues for the cap to be satisfiable: flag rather than shrink to zero.
            vetoes.append("crypto sleeve spread over too few venues for the per-venue cap")
            return targets
        for _ in range(10):
            by_venue: dict[str, float] = {}
            for s in syms:
                by_venue[venues[s]] = by_venue.get(venues[s], 0.0) + abs(targets[s])
            gross = sum(by_venue.values())
            over = {v: g for v, g in by_venue.items() if gross > 0 and g / gross > cap + 1e-9}
            if not over:
                break
            for venue, g in over.items():
                allowed = cap * (gross - g) / (1 - cap)
                for s in syms:
                    if venues[s] == venue:
                        targets[s] *= allowed / g
                vetoes.append(f"venue {venue}: {g / gross:.0%} of crypto sleeve, scaled to {cap:.0%}")
        return targets
