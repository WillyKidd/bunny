"""Fit YouTube-8M models from cached warm-up detections and judgments."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from bunny import EventualSuccessModel, Policy, execute
from bunny.core import ActionResult, ActionStatus, Candidate
from bunny.model import CalibrationExample, fit_eventual_success

from ..runner import write_json
from .data import ObjectQuery, YouTube8MData
from .processor import CostModel, evidence_bin, execution_config, make_processor

CALIBRATION_FILE = "calibration.json"
WARMUP_TARGETS = ("bottle", "bicycle", "dog", "remote")


def warmup_settings(data: YouTube8MData) -> dict:
    return {
        key: data.config[key]
        for key in ("warmup_k", "cohort_size", "tau", "verifier_cost")
    }


@dataclass(frozen=True)
class Calibration:
    models: dict[Policy, EventualSuccessModel]
    costs: CostModel
    initial_probability: float
    batch_cost: float

    @classmethod
    def load(cls, data: YouTube8MData) -> "Calibration":
        path = data.root / CALIBRATION_FILE
        if not path.is_file():
            raise ValueError(f"Missing {path}; run 'bunny-yt8m --calibrate' first")
        saved = json.loads(path.read_text())
        current = warmup_settings(data)
        if saved.get("settings", current) != current:
            raise ValueError(
                "Warm-up settings changed; run 'bunny-yt8m --calibrate' again"
            )
        return cls(
            {
                Policy(key): EventualSuccessModel(**value)
                for key, value in saved["models"].items()
            },
            CostModel(saved["evidence_boundaries"], saved["remaining_calls"]),
            saved["initial_probability"],
            saved["batch_cost"],
        )


def _observe(
    data: YouTube8MData, query: ObjectQuery, policy: Policy, k: int, batch_cost: float
) -> tuple[list[tuple[CalibrationExample, int]], int]:
    """Collect unresolved stages and future verifier calls for completed clips."""
    stages: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
    calls: dict[str, int] = defaultdict(int)
    outcomes: dict[str, bool] = {}

    def record(candidate: Candidate, result: ActionResult) -> None:
        video = str(candidate.video_id)
        calls[video] += result.verifier_calls
        if result.status == ActionStatus.UNRESOLVED:
            assert candidate.stage is not None and candidate.evidence is not None
            stages[video].append((candidate.stage, candidate.evidence, calls[video]))
        else:
            outcomes[video] = result.status == ActionStatus.ACCEPTED

    result = execute(
        query.order,
        make_processor(
            data.videos, query, None, batch_cost, data.config["verifier_cost"]
        ),
        policy=policy,
        config=execution_config(data.config, k),
        observe_action=record,
    )
    if policy == Policy.BUNNY_E and not result.reached_k:
        raise ValueError(f"warm-up query {query.target} did not reach K={k}")
    observations = [
        (
            CalibrationExample(evidence, stage, outcomes[video]),
            calls[video] - seen_calls,
        )
        for video in query.order
        if video in outcomes
        for stage, evidence, seen_calls in stages[video]
    ]
    return observations, len(result.video_ids)


def _fit_costs(observations: list[tuple[CalibrationExample, int]]) -> CostModel:
    positive = [example.evidence for example, _ in observations if example.evidence > 0]
    boundaries = np.quantile(positive, (0.2, 0.4, 0.6, 0.8)).tolist()
    bins: dict[str, list[list[int]]] = defaultdict(lambda: [[] for _ in range(6)])
    by_stage: dict[str, list[int]] = defaultdict(list)
    for example, remaining in observations:
        bins[example.stage][evidence_bin(boundaries, example.evidence)].append(
            remaining
        )
        by_stage[example.stage].append(remaining)
    return CostModel(
        boundaries,
        {
            stage: [mean(values or by_stage[stage]) for values in groups]
            for stage, groups in bins.items()
        },
    )


def calibrate(root: Path) -> Path:
    """Rebuild the shared PAINE warm-up calibration for both upstream orders."""
    data = YouTube8MData(
        root, root / "upstream_order" / "warmup.parquet", allow_subset=True
    )
    queries = [data.query(target, query_id=target) for target in WARMUP_TARGETS]
    total = sum(len(query.order) for query in queries)
    batch_cost = data.config["cohort_size"] * mean(
        len(data.videos[video].groups[0]) for query in queries for video in query.order
    )

    full_scan_observations, limit_observations = [], []
    accepted = 0
    for query in queries:
        # The full scan supplies Bunny-R's training data, the prior, and verifier costs.
        observations, matches = _observe(
            data, query, Policy.ORDERED_SCAN, len(query.order), batch_cost
        )
        full_scan_observations.extend(observations)
        accepted += matches
        if not matches:
            raise ValueError(f"warm-up query {query.target} has no matches")
        k = min(data.config["warmup_k"], matches)
        # The score-based LIMIT run supplies Bunny's training data.
        observations, _ = _observe(data, query, Policy.BUNNY_E, k, batch_cost)
        limit_observations.extend(observations)
        print(
            f"Warm-up {query.target}: K={k}, {len(observations)} training examples",
            flush=True,
        )

    costs = _fit_costs(full_scan_observations)
    models = {
        policy.value: asdict(
            fit_eventual_success((example for example, _ in observations), epsilon=1e-5)
        )
        for policy, observations in (
            (Policy.BUNNY, limit_observations),
            (Policy.BUNNY_R, full_scan_observations),
        )
    }
    output = root / CALIBRATION_FILE
    write_json(
        output,
        {
            "warmup_queries": list(WARMUP_TARGETS),
            "settings": warmup_settings(data),
            "models": models,
            "initial_probability": accepted / total,
            "batch_cost": batch_cost,
            **asdict(costs),
        },
    )
    return output
