"""Engine-side account state that must survive between daily runs: the
high-water mark (for the drawdown ladder), equity history, the positions the
engine expects after its last orders (for reconciliation), and the last run
date (so a run can't fire twice in one day)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class AccountState:
    high_water_mark: float = 0.0
    equity_history: list[list] = field(default_factory=list)   # [[date, equity], ...]
    expected_positions: dict[str, float] = field(default_factory=dict)
    last_run_date: str = ""
    broker: str = ""

    @classmethod
    def load(cls, path: Path) -> "AccountState":
        path = Path(path)
        return cls(**json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1))
        tmp.replace(path)  # atomic on the same volume

    def record_equity(self, date: str, equity: float) -> None:
        self.equity_history = [r for r in self.equity_history if r[0] != date] + [[date, equity]]
        self.high_water_mark = max(self.high_water_mark, equity)
