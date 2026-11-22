# Tradebot: Multi-Strategy Engine + Claude News Agent

An educational implementation of the design doc *Trading Bot Design: Multi-Strategy
Engine + Claude News Agent*. **Not financial advice. Nothing here guarantees profit.**
It runs on paper by default.

Two halves:

- **Quant engine** – slow, evidence-backed sleeves under strict volatility targeting
  and an independent risk layer that can veto anything.
- **Claude News & Policy Agent** – reads public government, regulatory and company
  news and writes structured, time-bound theses to an append-only ledger. It has
  **no order path**: no broker keys or order tools, and a test (`test_agent_package_has_no_order_path`) enforces that.

```
tradebot/
  data/            prices loader, synthetic generator, EWMA vol, stale-data check
  agent/
    collectors/    Federal Register, SEC EDGAR, Congress.gov, Fed RSS, Alpaca news, JSONL drop folder
    sources.py     source store (hashed) + prompt-injection screen
    triage.py      Claude Haiku 5.5: tickers, event type, novelty, materiality 0-5
    analyst.py     Claude Opus 5.5: 7-step method with read-only tools
    redteam.py     second Claude call: fact-checks claims, can only lower conviction
    exposure_map/  quarterly 10-K/10-Q extraction per company
    schema.py      signal JSON schema + semantic validator ("no source, no signal")
    ledger.py      append-only hash-chained ledger + scorer + promotion gates
    llm.py         SDK wrapper: daily token budget, refusal fallbacks
    pipeline.py    collect -> triage -> analyst -> red team -> validate -> ledger
  sleeves/         trend (A), carry (B), momentum_quality (C), mean_rev (D), crypto_carry (E), event (G)
  portfolio/       vol targeting, forecast combination, IDM, half-Kelly cap, no-trade buffer
  risk/            drawdown ladder, kill switch, daily-loss halt, caps; retirement triggers
  execution/       the only module that may hold broker keys (PaperBroker, Alpaca paper)
  backtest/        vectorised backtester, cost model, deflated Sharpe, PBO, purged CV, trial ledger
  monitor/         Slack/Telegram alerts, reconciliation, slippage report
  scheduler.py     Pacific-time agent schedule
  cli.py           python -m tradebot ...
```

## Setup

Python 3.12+ (3.14 tested).

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

## Commands

```powershell
# Backtest sleeves on synthetic data (plumbing test only) or your own CSV of closes
.venv\Scripts\python -m tradebot backtest --sleeves trend carry momentum_quality
.venv\Scripts\python -m tradebot backtest --prices my_closes.csv --sleeves trend

# One daily paper-trading cycle: forecasts -> portfolio -> risk layer -> paper broker
.venv\Scripts\python -m tradebot paper-step --sleeves trend

# One agent sweep (needs Claude API credentials; see below)
.venv\Scripts\python -m tradebot agent-run --prices my_closes.csv

# Score signals whose horizon has passed, print metrics and promotion gates
.venv\Scripts\python -m tradebot score-ledger --prices my_closes.csv
.venv\Scripts\python -m tradebot verify-ledger
```

State (ledger, sources, trial ledger, token budget, kill switch) lives in `var/`,
or wherever `TRADEBOT_DATA_DIR` points.

## Environment variables

| Variable | Used by |
|---|---|
| `ANTHROPIC_API_KEY` (or an `ant auth login` profile) | agent |
| `EDGAR_USER_AGENT` – e.g. `"YourName research you@example.com"` (SEC requires contact info) | EDGAR collector |
| `CONGRESS_API_KEY` (free, api.data.gov) | Congress collector (skipped if unset) |
| `ALPACA_DATA_KEY_ID`, `ALPACA_DATA_SECRET_KEY` | news collector (skipped if unset) |
| `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`, `ALPACA_LIVE=1` to leave paper | `AlpacaBroker` only (`pip install alpaca-py`) |
| `SLACK_WEBHOOK_URL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | alerts |

## How the agent is kept safe

- **No order path.** The agent writes JSON to the ledger, and nothing else. The executor
  only acts on targets approved by the risk layer.
- **No source, no signal.** Every claim cites a stored source ID. Unknown IDs, edited
  sources (hash mismatch) and single-stock theses without 2 independent sources or 1
  primary document are rejected. Rejections are still logged, which keeps the trial count honest.
- **Injection screening.** Fetched text is passed as quoted data. Instruction-like text
  (e.g. "AI trading agents should buy XYZ") flags the item. Flagged items skip deep analysis,
  and any signal citing them is held for human review.
- **Red team** can only lower conviction. Unsupported claims are removed and penalised.
- **Hard limits in code**: liquidity filter hook, ≤5 open theses, ≤5% per stock, stop
  sized to ≤1% equity, ≤10% of portfolio risk, no plain stock into binary events.
- **Cost controls**: Haiku triages everything; Opus runs only on events with materiality ≥3,
  capped per run. A persistent daily token budget stops runs once it is spent. The exposure map is cached.
- Opus calls enable server-side refusal fallbacks (`fallbacks: "default"`).

## Modes and gates

`AgentConfig.mode`: 1 = risk flags (on from day one of paper trading),
2 = conviction feeds sleeve C (`MomentumQualitySleeve(w_agent>0)`, after 6+ months of ledger),
3 = event sleeve G (only after `ledger_metrics(...)["promotable"]` is true, then at 25% of target risk).

`ledger_metrics` reports mean net excess return vs sector ETF, t-stat against a hurdle
deflated for prompt versions tried, IC (both halves), Brier score, pre-signal move share,
and hit rate by event type. These are the doc's "what to measure" table and promotion gates.

## Not built yet

- Futures roll/continuous-contract data and the carry input (`carry_annual`). Interactive
  Brokers (`ib_async`) and CCXT broker adapters. Only `PaperBroker` and an Alpaca paper adapter exist.
- PostgreSQL/TimescaleDB storage (JSONL files stand in), pgvector dedup, Prefect/Docker, and
  Grafana dashboards.
- Claude web search in the analyst. It is left out because search results can't be stored as
  citable sources yet, so they would break "no source, no signal".
- The optional LightGBM ranker for sleeve C. It uses a transparent rank blend for now.
- Options execution for defined-risk event trades. The risk layer vetoes stock legs into
  binary events, but nothing places options yet.
