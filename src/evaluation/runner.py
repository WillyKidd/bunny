"""Compare execution policies on one query, independent of the dataset."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from bunny.core import ExecutionConfig, ExecutionResult, Policy, VideoProcessor
from bunny.executor import InitialEstimator, ProbabilityModel, execute


class Measurement(Protocol):
    def summary(self, result: ExecutionResult) -> dict: ...


Processor = TypeVar("Processor", bound=VideoProcessor)


def compare_methods(
    query: str,
    order: Sequence[str],
    make_processor: Callable[[], Processor],
    *,
    config: ExecutionConfig,
    models: Mapping[Policy, ProbabilityModel],
    initial_estimate: InitialEstimator,
    time_processor: Callable[[Processor], Measurement] | None = None,
    frame_key: Literal["clip_frames", "detector_frames"] = "clip_frames",
    include_trace: bool = False,
) -> list[dict]:
    """Share query inputs, never frame histories or timing counters."""
    rows = []
    for policy in Policy:
        processor = make_processor()
        measurement = time_processor(processor) if time_processor else None
        result = execute(
            order,
            processor,
            policy=policy,
            config=config,
            model=models.get(policy),
            initial_estimate=initial_estimate if policy == Policy.BUNNY_R else None,
        )
        row = {
            "query": query,
            "method": policy.value,
            "k": result.requested_k,
            "reached_k": result.reached_k,
            "results": len(result.video_ids),
            "video_ids": list(result.video_ids),
            "cost": result.total_cost,
            frame_key: result.scored_frames,
            "verifier_calls": result.verifier_calls,
            "videos_explored": result.videos_explored,
            "videos_refined": result.videos_refined,
        }
        if include_trace:
            row["trace"] = [
                {
                    "step": step.sequence,
                    "action": step.action,
                    "videos": [order[rank - 1] for rank in step.ranks],
                    "stage": step.stage,
                    "cost": step.cost,
                    "accepted": step.accepted,
                }
                for step in result.trace
            ]
        if measurement:
            row.update(measurement.summary(result))
        rows.append(row)
    return rows


def write_json(path: Path, value: dict) -> None:
    """Publish only complete checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
