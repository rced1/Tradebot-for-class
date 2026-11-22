"""Agent pipeline: collect -> store -> triage -> (materiality >= 3) analyst ->
red team -> schema validator -> ledger.

Output goes only to the ledger. Nothing in this module (or the agent package)
can place an order.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable

import pandas as pd

from tradebot.config import Settings

from .analyst import PROMPT_VERSION as ANALYST_PV, AnalystTools, analyze
from .collectors.base import Collector
from .exposure_map.exposure import ExposureMap
from .ledger import SignalLedger, naive
from .llm import BudgetExceeded, ClaudeClient, ModelRefused, TokenBudget
from .redteam import PROMPT_VERSION as REDTEAM_PV, red_team
from .schema import validate_signal
from .sources import SourceStore
from .triage import TriageResult, triage

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    collected: int = 0
    new: int = 0
    triaged: int = 0
    material: int = 0
    held_items: int = 0
    accepted: list[str] = field(default_factory=list)
    held: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    budget_stopped: bool = False


class AgentPipeline:
    def __init__(self, settings: Settings, collectors: list[Collector],
                 prices: Callable[[list[str]], pd.DataFrame], llm: ClaudeClient | None = None,
                 is_liquid: Callable[[str], bool] | None = None, max_deep_per_run: int | None = None):
        self.s = settings
        self.collectors = collectors
        self.store = SourceStore(settings.source_store_path)
        self.ledger = SignalLedger(settings.ledger_path)
        self.exposures = ExposureMap(settings.data_dir / "exposure_map.json")
        self.llm = llm or ClaudeClient(TokenBudget(settings.data_dir / "api_budget.json",
                                                   settings.agent.daily_budget_usd))
        self.tools = AnalystTools(self.store, prices, self.exposures, self.ledger)
        self.is_liquid = is_liquid
        # Deep analysis runs only on the top events of each sweep.
        self.max_deep_per_run = max_deep_per_run or settings.agent.max_deep_per_run

    def collect(self, report: RunReport) -> list:
        new_docs = []
        for c in self.collectors:
            docs = c.safe_fetch()
            report.collected += len(docs)
            new_docs += [d for d in docs if self.store.add(d)]
        report.new = len(new_docs)
        return new_docs

    def run(self) -> RunReport:
        report = RunReport()
        a = self.s.agent
        new_docs = self.collect(report)

        material = []
        for doc in new_docs:
            try:
                t = triage(self.llm, doc, a.triage_model)
            except BudgetExceeded:
                report.budget_stopped = True
                break
            except (ModelRefused, ValueError) as e:
                report.errors.append(f"triage {doc.id}: {e}")
                continue
            report.triaged += 1
            self.ledger.append_event("triage", asdict(t))
            if t.suspicious_instructions:
                report.held_items += 1
                self.ledger.append_event("review_hold", {"source_id": doc.id, "reason": "instruction-like text",
                                                         "flags": doc.injection_flags})
            elif t.is_material(a.materiality_threshold):
                material.append(t)
        report.material = len(material)

        self._deep_many(material, report)
        return report

    def _deep_many(self, material: list, report: RunReport) -> None:
        material = sorted(material, key=lambda t: (t.materiality, t.novelty), reverse=True)
        for t in material[: self.max_deep_per_run]:
            if report.budget_stopped:
                break
            try:
                self._deep(t, report)
                self.ledger.append_event("deep_done", {"source_id": t.source_id})
            except BudgetExceeded:
                report.budget_stopped = True
            except Exception as e:  # one bad event must not kill the run
                log.exception("deep analysis failed for %s", t.source_id)
                report.errors.append(f"analyst {t.source_id}: {e}")
                self.ledger.append_event("deep_error", {"source_id": t.source_id, "error": str(e)[:500]})

    def retry_failed(self, days: int = 1) -> RunReport:
        """Deep-analyse material items from the last `days` days that never got a
        finished analysis (errors, or skipped by the per-sweep cap). Collected
        items are deduplicated, so a normal sweep would never revisit them."""
        report = RunReport()
        a = self.s.agent
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        done = {r["payload"]["source_id"] for r in self.ledger.records("deep_done")}
        seen, todo = set(), []
        for r in self.ledger.records("triage"):
            if naive(r["recorded_at"]) < naive(cutoff):
                continue
            t = TriageResult(**r["payload"])
            if t.source_id in done or t.source_id in seen or t.source_id not in self.store:
                continue
            if t.is_material(a.materiality_threshold):
                seen.add(t.source_id)
                todo.append(t)
        report.material = len(todo)
        self._deep_many(todo, report)
        return report

    def _deep(self, t, report: RunReport) -> None:
        a = self.s.agent
        thesis = analyze(self.llm, a.analyst_model, self.tools, t, effort=a.analysis_effort)
        rt = red_team(self.llm, a.redteam_model, self.store, thesis, effort=a.analysis_effort)
        now = datetime.now(timezone.utc)
        signal = {
            "signal_id": f"sig_{now:%Y-%m-%d}_{now:%H%M%S%f}",
            "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": a.analyst_model,
            "prompt_version": f"{ANALYST_PV}+{REDTEAM_PV}",
            "redteam": rt.review,
            **rt.thesis,
        }
        v = validate_signal(signal, self.store, self.is_liquid)
        if not v.ok:
            status = "rejected"
            signal["review_hold"] = False
            report.rejected.append(signal["signal_id"])
            self.ledger.append_event("validation_errors", {"signal_id": signal["signal_id"], "errors": v.errors})
        elif v.hold_for_review:
            status = "held_for_review"
            signal["review_hold"] = True
            report.held.append(signal["signal_id"])
        else:
            status = "accepted"
            signal["review_hold"] = False
            report.accepted.append(signal["signal_id"])
        # Rejected signals stay in the ledger so the number of trials is honest.
        self.ledger.append_signal(signal, status=status)
