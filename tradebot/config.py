"""Central configuration. Every number here comes from the design doc.

Values are plain dataclasses so they can be overridden in tests or from a
TOML/JSON file later without touching strategy code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TRADEBOT_DATA_DIR", ROOT / "var"))


@dataclass(frozen=True)
class SleeveBudget:
    name: str
    risk_share: float  # share of portfolio risk budget
    enabled: bool


# Risk shares from the "Strategy sleeves" table. Phase gating is applied via
# `enabled`; the portfolio renormalises over enabled sleeves.
SLEEVES: dict[str, SleeveBudget] = {
    "trend": SleeveBudget("trend", 0.40, True),            # Phase 1
    "carry": SleeveBudget("carry", 0.15, True),            # Phase 2
    "momentum_quality": SleeveBudget("momentum_quality", 0.25, True),  # Phase 2
    "mean_rev": SleeveBudget("mean_rev", 0.10, False),     # Year 2
    "crypto_carry": SleeveBudget("crypto_carry", 0.10, False),  # Year 2, 0-10%
    "event": SleeveBudget("event", 0.00, False),           # 0% until promotion, max 10%
}


@dataclass(frozen=True)
class RiskLimits:
    portfolio_vol_target: float = 0.12          # 10-15% annual
    drawdown_ladder: tuple[tuple[float, float], ...] = (
        (-0.10, 0.75),   # -10% -> cut risk 25%
        (-0.15, 0.50),   # -15% -> cut 50%
        (-0.20, 0.00),   # -20% -> flatten, manual review
    )
    daily_loss_vol_multiple: float = 3.0        # halt at 3x expected daily vol
    max_single_instrument_risk: float = 0.20    # <= 20% of total risk
    max_margin_to_equity: float = 0.30
    max_crypto_venue_share: float = 1 / 3
    # Event sleeve
    event_max_loss_per_thesis: float = 0.01     # stop sized to lose <= 1% equity
    event_max_single_stock: float = 0.05        # <= 5% of equity
    event_max_open_theses: int = 5
    event_max_risk_share: float = 0.10
    # Data / orders
    max_data_staleness_days: int = 3
    fat_finger_multiple: float = 3.0            # reject notional > 3x expected
    # Kelly
    kelly_fraction: float = 0.5
    sharpe_haircut: float = 0.5


@dataclass(frozen=True)
class LiquidityFilter:
    min_market_cap: float = 2e9
    min_adv_dollars: float = 20e6


@dataclass(frozen=True)
class AgentConfig:
    triage_model: str = "claude-haiku-5-5"
    # Cheap profile: Sonnet 5.5 for analysis and red team (the doc's money-saving
    # option). Set both to "claude-opus-5-5" for the full-strength analyst.
    analyst_model: str = "claude-sonnet-5-5"
    redteam_model: str = "claude-sonnet-5-5"
    analysis_effort: str = "medium"
    materiality_threshold: int = 3
    max_deep_per_run: int = 3          # deep analyses per sweep (top events only)
    daily_budget_usd: float = 1.00     # hard stop on API spend per day
    prompt_version_triage: str = "triage-v1"
    prompt_version_analyst: str = "analyst-v1"
    prompt_version_redteam: str = "redteam-v1"
    # 1 = risk flags, 2 = feature, 3 = event sleeve. Mode 1 is on from day one.
    mode: int = 1
    approval_threshold_equity_frac: float = 0.02  # Mode 3 trades above this need phone approval
    edgar_user_agent: str = os.environ.get("EDGAR_USER_AGENT", "tradebot-research admin@example.invalid")


@dataclass(frozen=True)
class PaperTradingConfig:
    """Phase 1 on Alpaca: trend sleeve A on liquid ETF proxies (no futures at
    Alpaca). Picked for diversification across equities, rates, credit,
    commodities and the dollar; all trade millions of dollars a day."""
    universe: tuple[str, ...] = (
        "SPY", "QQQ", "IWM", "EFA", "EEM",      # equities
        "TLT", "IEF", "TIP", "LQD",             # rates / credit
        "GLD", "SLV", "USO", "DBA", "DBC",      # commodities
        "UUP", "FXY",                           # currencies (FXE dropped: same bet as UUP, inverted)
        "VNQ",                                  # real estate
    )
    sleeves: tuple[str, ...] = ("trend",)
    history_years: float = 5.0
    # Treat 25% of ETF notional as "margin" for the risk layer's 30% cap,
    # i.e. gross exposure stays under ~1.2x equity.
    etf_margin_rate: float = 0.25
    cost_bps: float = 3.0                   # one-way, liquid ETFs
    max_order_equity_frac: float = 0.60     # fat-finger ceiling per order
    min_trade_notional: float = 100.0
    buffer_frac: float = 0.10


@dataclass
class Settings:
    paper: PaperTradingConfig = field(default_factory=PaperTradingConfig)
    risk: RiskLimits = field(default_factory=RiskLimits)
    liquidity: LiquidityFilter = field(default_factory=LiquidityFilter)
    agent: AgentConfig = field(default_factory=AgentConfig)
    sleeves: dict[str, SleeveBudget] = field(default_factory=lambda: dict(SLEEVES))
    data_dir: Path = DATA_DIR

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "signal_ledger.jsonl"

    @property
    def source_store_path(self) -> Path:
        return self.data_dir / "sources.jsonl"

    @property
    def trial_ledger_path(self) -> Path:
        return self.data_dir / "trial_ledger.jsonl"


SETTINGS = Settings()
