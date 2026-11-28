"""Agent schedule (Pacific time), from the pipeline diagram:

  05:30            pre-market sweep
  06:30-13:00      triage every 15 minutes (market hours)
  13:30            post-close sweep
  on release       FOMC / CPI / jobs (add dates to RELEASES)
  weekends         refresh exposure map, review/score the ledger

`due_jobs(now)` is pure so it can be tested; run it from cron/Prefect every
15 minutes, or use `run_forever` for a single-box setup.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Callable
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")
RELEASES: set[str] = set()  # ISO datetimes (PT) of scheduled macro releases, e.g. "2026-12-10T11:00"


def due_jobs(now: datetime) -> list[str]:
    t = now.astimezone(PT)
    hm = t.hour * 60 + t.minute
    jobs = []
    if t.weekday() >= 5:
        if t.weekday() == 5 and hm == 9 * 60:
            jobs += ["refresh_exposure_map", "score_ledger"]
        return jobs
    if hm == 5 * 60 + 30:
        jobs.append("sweep")
    elif 6 * 60 + 30 <= hm <= 13 * 60 and t.minute % 15 == 0:
        jobs.append("sweep")
    elif hm == 13 * 60 + 30:
        jobs += ["sweep", "score_ledger"]
    if t.strftime("%Y-%m-%dT%H:%M") in RELEASES:
        jobs.append("sweep")
    return sorted(set(jobs))


def run_forever(handlers: dict[str, Callable[[], object]]) -> None:  # pragma: no cover
    while True:
        now = datetime.now(PT).replace(second=0, microsecond=0)
        for job in due_jobs(now):
            try:
                handlers[job]()
            except Exception as e:
                from tradebot.monitor.alerts import alert
                alert(f"job {job} failed: {e}")
        nxt = now + timedelta(minutes=1)
        time.sleep(max(1, (nxt - datetime.now(PT)).total_seconds()))
