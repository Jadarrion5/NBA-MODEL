"""Project paths, seasons and secrets.

Secrets come from .env locally and from GitHub Actions secrets in the cloud.
They are read only when asked for, so code that does not need a key still runs
without one.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = DATA_DIR / "models"
BACKTEST_DIR = DATA_DIR / "backtest"
WEB_DIR = ROOT / "web"

load_dotenv(ROOT / ".env")

# Seasons (DECISIONS 32). The backtest model trains on TRAIN_SEASONS and is tested
# on BACKTEST_SEASON. The live model trains on LIVE_TRAIN_SEASONS plus LIVE_SEASON so far.
TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]
BACKTEST_SEASON = "2025-26"
LIVE_TRAIN_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
LIVE_SEASON = "2026-27"

N_SIMS = 10_000

# How the bookmaker margin is removed: "multiplicative" or "power" (see odds.py).
NO_VIG_METHOD = "multiplicative"


class MissingSecret(RuntimeError):
    pass


def secret(name: str) -> str:
    """Return a required secret, or fail loudly instead of running with an empty value."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingSecret(
            f"{name} is not set. Add it to .env locally or to GitHub Actions secrets."
        )
    return value
