"""Bind one Charades query to the executor, with or without live CLIP timing."""

from __future__ import annotations

import numpy as np

from bunny import ExecutionConfig, Policy
from bunny.operators.scoring import EmpiricalReference, PreparedClipScorer

from ..calibration import clip_initial_estimator
from ..runner import compare_methods
from .calibration import CharadesCalibration
from .data import AnnotationVerifier, CharadesData
from .processor import CharadesProcessor
from .timing import Timing


def compare_query(
    data: CharadesData,
    query: str,
    vector: np.ndarray,
    order: list[str],
    positives: dict[str, set[int]],
    calibration: CharadesCalibration,
    *,
    config: ExecutionConfig,
    verifier_cost: float,
    timing: Timing | None = None,
) -> list[dict]:
    reference = EmpiricalReference(calibration.reference_embeddings @ vector)
    initial_estimate = clip_initial_estimator(
        calibration.prior,
        lambda video: len(data.frame_ids[video]),
        len(data.frame_ids),
        verifier_cost,
    )

    def make_processor() -> CharadesProcessor:
        scorer = (
            timing.scorer(vector) if timing else PreparedClipScorer(vector, data.embeddings)
        )
        return CharadesProcessor(
            frame_ids=data.frame_ids,
            reference=reference,
            scorer=scorer,
            verifier=AnnotationVerifier(positives),
            verifier_cost=verifier_cost,
        )

    return compare_methods(
        query,
        order,
        make_processor,
        config=config,
        models={Policy.BUNNY: calibration.model, Policy.BUNNY_R: calibration.model},
        initial_estimate=initial_estimate,
        time_processor=timing.measure if timing else None,
    )
