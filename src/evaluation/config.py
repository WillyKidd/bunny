"""Experiment settings shared by the dataset CLIs."""

import json
import math
from pathlib import Path

from bunny.core import ExecutionConfig, ReplayOptions


def load_config(root: Path, defaults: Path) -> dict:
    settings = json.loads(defaults.read_text())
    path = root / "config.json"
    if path.is_file() and path.resolve() != defaults.resolve():
        settings.update(json.loads(path.read_text()))
    cost = settings["verifier_cost"]
    if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0:
        raise ValueError("verifier_cost in config.json must be positive and finite")
    return settings


def execution_settings(
    settings: dict,
    *,
    k: int | None = None,
    warmup: bool = False,
    replay: ReplayOptions | None = None,
) -> ExecutionConfig:
    return ExecutionConfig(
        k=settings["warmup_k" if warmup else "k"] if k is None else k,
        cohort_size=settings["cohort_size"],
        tau=settings["tau"],
        replay=replay or ReplayOptions(),
    )
