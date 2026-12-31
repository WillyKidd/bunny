"""Bind one V3C1 query to the shared executor and the fitted models."""

from __future__ import annotations

import json

from bunny import EventualSuccessModel, ExecutionConfig, Policy, ReplayOptions
from bunny.operators import FrameScorer, FrameVerifier
from bunny.operators.scoring import PreparedClipScorer
from bunny.operators.verification import CachedQwenVerifier

from ..calibration import clip_initial_estimator
from ..config import execution_settings
from ..runner import compare_methods
from .data import QueryScores, V3C1Data
from .live import LiveModels
from .processor import V3C1Processor


def load_parameters(data: V3C1Data) -> dict:
    path = data.calibration_path
    if not path.exists():
        command = "bunny-v3c1 calibrate" + (" --live" if data.live else "")
        raise ValueError(f"Missing {path}; run '{command}' first")
    parameters = json.loads(path.read_text())
    if parameters.get("reference_sha256") != data.reference_digest():
        raise ValueError(
            "score reference differs from calibration; run 'bunny-v3c1 calibrate' again"
        )
    return parameters


def success_model(parameters: dict) -> EventualSuccessModel:
    value = parameters["bunny_model"]
    return EventualSuccessModel(
        alpha=float(value["alpha"]),
        beta=float(value["beta"]),
        gamma={key: float(coefficient) for key, coefficient in value["gamma"].items()},
        epsilon=float(value.get("epsilon", 1e-5)),
    )


def make_processor(
    evidence: QueryScores,
    *,
    scorer: FrameScorer | None = None,
    verifier: FrameVerifier | None = None,
) -> V3C1Processor:
    data = evidence.data
    assert evidence.description_vectors is not None
    return V3C1Processor(
        videos=data.videos,
        normalize_score=None if evidence.raw else evidence.percentile,
        scorer=scorer
        or PreparedClipScorer(evidence.description_vectors, data.embeddings),
        verifier=verifier
        or CachedQwenVerifier(data.judgments_by_query.get(evidence.query_id, {})),
        verifier_cost=float(data.config["verifier_cost"]),
    )


def execution_config(data: V3C1Data, *, warmup: bool = False) -> ExecutionConfig:
    return execution_settings(
        data.config,
        warmup=warmup,
        replay=ReplayOptions(
            initial_batch_charged=data.config.get("initial_batch_charged", False)
        ),
    )


def compare_query(
    evidence: QueryScores,
    parameters: dict,
    *,
    live: LiveModels | None = None,
) -> list[dict]:
    data = evidence.data
    model = success_model(parameters)
    prior = parameters.get("initial_prior")
    if prior is None:
        raise ValueError("missing initial prior; run 'bunny-v3c1 calibrate' again")

    def processor() -> V3C1Processor:
        if live is None:
            return make_processor(evidence)
        assert evidence.description_vectors is not None
        return make_processor(
            evidence,
            scorer=live.scorer(evidence.description_vectors),
            verifier=live.verifier(data.query_text(evidence.query_id)),
        )

    return compare_methods(
        evidence.query_id,
        evidence.upstream_video_ids,
        processor,
        config=execution_config(data),
        models={Policy.BUNNY: model, Policy.BUNNY_R: model},
        initial_estimate=clip_initial_estimator(
            prior,
            lambda video: len(data.videos[video].frame_ids),
            len(data.videos),
            float(data.config["verifier_cost"]),
        ),
        time_processor=live.measure if live else None,
        include_trace=True,
    )
