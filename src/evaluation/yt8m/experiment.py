"""Bind a YouTube-8M query to the shared Bunny executor."""

from __future__ import annotations

from collections.abc import Hashable
from functools import partial

from bunny.core import InitialEstimate

from ..runner import compare_methods
from .calibration import Calibration
from .data import ObjectQuery, YouTube8MData
from .processor import execution_config, make_processor
from .timing import Timing


def compare_query(
    data: YouTube8MData,
    query_id: str,
    query: ObjectQuery,
    calibration: Calibration,
    timing: Timing | None = None,
) -> list[dict]:
    verifier_cost = data.config["verifier_cost"]

    def unprocessed(video_id: Hashable, _rank: int) -> InitialEstimate:
        video = data.videos[str(video_id)]
        return InitialEstimate(
            probability=calibration.initial_probability,
            remaining_cost=calibration.costs.remaining(
                video.frame_count, "sparse", 0.0, verifier_cost
            ),
        )

    return compare_methods(
        query_id,
        query.order,
        partial(
            make_processor,
            data.videos,
            query,
            calibration.costs,
            calibration.batch_cost,
            verifier_cost,
        ),
        config=execution_config(data.config),
        models=calibration.models,
        initial_estimate=unprocessed,
        time_processor=partial(timing.attach, target=query.target) if timing else None,
        frame_key="detector_frames",
    )
