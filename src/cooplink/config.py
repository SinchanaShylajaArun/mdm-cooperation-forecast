"""Load the project configuration (see docs/SPEC.md, section 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

REQUIRED_SECTIONS = ("data", "pairs", "task", "splits", "timestral", "mapping", "metrics")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read a YAML config and check the pieces the pipeline relies on."""
    with open(path) as f:
        cfg = yaml.safe_load(f)

    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"config {path} is missing sections: {missing}")

    splits = cfg["splits"]
    years = [*splits["warmup_years"], splits["train_year"], splits["validation_year"], splits["test_year"]]
    if years != sorted(years) or len(set(years)) != len(years):
        raise ValueError(f"split years must be distinct and in time order, got {years}")

    task = cfg["task"]
    if task["origin_step_days"] < task["horizon_days"]:
        raise ValueError("origin_step_days < horizon_days would make label windows overlap")

    return cfg
