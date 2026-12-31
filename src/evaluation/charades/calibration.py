"""Bind Charades orders, CLIP embeddings and annotation outcomes to warm-up."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from bunny.core import ExecutionConfig
from bunny.model import EventualSuccessModel
from bunny.operators.scoring import EmpiricalReference, PreparedClipScorer

from ..calibration import (
    WARMUP_REFERENCE_FILE,
    collect_warmup,
    fit_rank_prior,
    fit_warmup,
    load_reference_frames,
    save_reference_frames,
)
from ..upstream import order_for_query
from .data import AnnotationVerifier, CharadesData
from .processor import CharadesProcessor

LIVE_FORMAT = "bunny-charades-live-calibration-v1"
PREPARED_FORMAT = "bunny-charades-calibration-v1"


def reference_file(path: Path, *, live: bool) -> Path:
    if live:
        return path.with_suffix(".reference.npy")
    return path.with_name(WARMUP_REFERENCE_FILE)


def input_digests(
    data: CharadesData, orders: Path, queries: Path
) -> dict[str, str | None]:
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if data.prepared is None:
        return {
            "clip_model": data.clip_model,
            "orders": digest(orders),
            "queries": digest(queries),
        }

    return {
        "prepared": digest(data.prepared / "manifest.json"),
        "orders": digest(orders),
        "queries": digest(queries),
        "query_vectors": digest(path)
        if (path := data.prepared / "query_vectors.npz").exists()
        else None,
    }


@dataclass(frozen=True)
class CharadesCalibration:
    model: EventualSuccessModel
    prior: dict
    reference_embeddings: np.ndarray

    @classmethod
    def load(
        cls, path: Path, data: CharadesData, inputs: dict, verifier_cost: float
    ) -> CharadesCalibration:
        saved = json.loads(path.read_text())
        live = data.prepared is None
        if saved.get("format") != (LIVE_FORMAT if live else PREPARED_FORMAT):
            raise ValueError("unsupported Charades calibration format")
        if saved["inputs"] != inputs or saved["verifier_cost"] != verifier_cost:
            raise ValueError(
                "calibration uses different inputs or verifier cost; calibrate again"
            )
        reference_path = reference_file(path, live=live)
        if (
            hashlib.sha256(reference_path.read_bytes()).hexdigest()
            != saved["reference_sha256"]
        ):
            raise ValueError(
                "score reference differs from calibration; calibrate again"
            )
        prior = saved["initial_prior"]
        if not isinstance(prior, dict) or prior.get("kind") not in {
            "rank",
            "log_rank",
            "constant",
        }:
            raise TypeError("expected a rank or constant prior; run calibration again")
        return cls(
            EventualSuccessModel(**saved["model"]),
            prior,
            np.load(reference_path, mmap_mode="r")
            if live
            else data.reference_embeddings(load_reference_frames(reference_path)),
        )


def calibrate_clip(
    data: CharadesData,
    queries: Sequence[str],
    vector_for: Callable[[str], np.ndarray],
    positives_for: Callable[[str], dict[str, set[int]]],
    *,
    orders: dict[str, list[str]],
    prior: dict | None,
    config: ExecutionConfig,
    verifier_cost: float,
    reference_path: Path,
    load_embeddings: Callable[[str, Sequence[int]], np.ndarray] | None = None,
) -> dict:
    """Normalize the observed stage scores after collecting the reference frames."""
    vectors = {query: vector_for(query) for query in queries}
    upstream = {query: order_for_query(orders, query) for query in queries}
    live = load_embeddings is not None

    def raw_query(query: str):
        vector = vectors[query]
        return upstream[query], CharadesProcessor(
            frame_ids=data.frame_ids,
            scorer=PreparedClipScorer(vector, load_embeddings or data.embeddings),
            verifier=AnnotationVerifier(positives_for(query)),
            reference=None,
            verifier_cost=verifier_cost,
        )

    frames, traces = collect_warmup(queries, raw_query, config)
    if not live:
        save_reference_frames(reference_path, frames)
    embeddings = data.reference_embeddings(sorted(frames), load_embeddings)

    def normalizer_for(query: str):
        reference = EmpiricalReference(embeddings @ vectors[query])
        return lambda score: reference.percentile(score.values[0])

    model, states = fit_warmup(traces, normalizer_for)
    if live:
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = reference_path.with_suffix(".tmp.npy")
        np.save(temporary, embeddings)
        temporary.replace(reference_path)
    return {
        "format": LIVE_FORMAT if live else PREPARED_FORMAT,
        "warmup_queries": list(queries),
        "warmup_k": config.k,
        "tau": config.tau,
        "verifier_cost": verifier_cost,
        "reference_frames": len(frames),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "completed_videos": sum(len(trace.outcomes) for trace in traces.values()),
        "states": states,
        "model": asdict(model),
        "initial_prior": prior or fit_rank_prior(upstream, traces),
    }
