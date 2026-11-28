"""Load KEY=VALUE pairs from a local `.env` file into the environment.

The file is gitignored. Existing environment variables win, so a secrets
manager or shell export always overrides the file.
"""
from __future__ import annotations

import os
from pathlib import Path

from tradebot.config import ROOT


def load_dotenv(path: Path | None = None) -> list[str]:
    """Returns the names (never the values) of variables it set."""
    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        return []
    loaded = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def alpaca_keys() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if not (key and secret):
        raise RuntimeError("Alpaca keys missing: set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY "
                           "(in .env or the environment). Use your *paper* account keys.")
    return key, secret
