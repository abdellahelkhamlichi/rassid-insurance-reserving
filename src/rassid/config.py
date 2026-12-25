"""Settings and folders."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("RASSID_HOME", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
REFERENCE = ROOT / "data" / "reference"
EVIDENCE = ROOT / "artifacts" / "evidence"
CACHE = ROOT / "data" / "cache"


@lru_cache
def settings() -> dict:
    return yaml.safe_load((ROOT / "configs" / "rassid.yaml").read_text())
