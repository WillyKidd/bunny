"""Collect raw CLIP scores and outcomes once, then normalize them for fitting."""

import csv
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np

from bunny.core import (
    ActionResult,
    ActionStatus,
    Candidate,
    ExecutionConfig,
    InitialEstimate,
    Policy,
    VideoProcessor,
)
from bunny.executor import InitialEstimator, execute
from bunny.model import CalibrationExample, EventualSuccessModel, fit_eventual_success
from bunny.operators import FrameScore, FrameScorer
from bunny.operators.scoring import CLIP_BATCH_SIZE, ClipEncoder

from .clip_stages import remaining_cost

WARMUP_REFERENCE_FILE = "warmup_scored_frames.csv"
FrameKey = tuple[str, int]


class WarmupProcessor(VideoProcessor, Protocol):
    scorer: FrameScorer


WarmupQuery = Callable[[str], tuple[Sequence[str], WarmupProcessor]]


def live_warmup_embeddings(
    encoder: ClipEncoder, read_image: Callable[[str, int], object]
) -> Callable[[str, Sequence[int]], np.ndarray]:
    """Embed each reached frame once and reuse it for the reference set."""
    cache: dict[str, dict[int, np.ndarray]] = {}

    def load(video: str, frame_ids: Sequence[int]) -> np.ndarray:
        vectors = cache.setdefault(video, {})
        missing = [frame for frame in frame_ids if frame not in vectors]
        for start in range(0, len(missing), CLIP_BATCH_SIZE):
            batch = missing[start : start + CLIP_BATCH_SIZE]
            images = [read_image(video, frame) for frame in batch]
            vectors.update(zip(batch, encoder.images(images), strict=True))
        return np.stack([vectors[frame] for frame in frame_ids])

    return load


def save_reference_frames(path: Path, frames: Iterable[FrameKey]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("video_id", "frame_idx"))
        writer.writerows(sorted(frames))
    temporary.replace(path)


def load_reference_frames(path: Path) -> list[FrameKey]:
    with path.open(newline="") as source:
        frames = [
            (row["video_id"], int(row["frame_idx"])) for row in csv.DictReader(source)
        ]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("reference must contain distinct scored frames")
    return frames


@dataclass
class WarmupScorer:
    """Keep raw score maxima for fitting without changing the processor's scores."""

    scorer: FrameScorer
    frames: set[FrameKey] = field(default_factory=set, init=False)
    maxima: dict[str, FrameScore] = field(default_factory=dict, init=False)

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]:
        scores = self.scorer.score_frames(video_id, frame_ids)
        self.frames.update((video_id, frame) for frame in scores)
        values = [score.values for score in scores.values()]
        if video_id in self.maxima:
            values.append(self.maxima[video_id].values)
        if values:
            self.maxima[video_id] = FrameScore(
                tuple(max(column) for column in zip(*values, strict=True))
            )
        return scores


@dataclass
class CalibrationTrace:
    """Stage maxima and observed outcomes for one warm-up query."""

    stages: dict[str, list[tuple[str, FrameScore]]] = field(
        default_factory=dict, init=False
    )
    outcomes: dict[str, bool] = field(default_factory=dict, init=False)

    def record(
        self, candidate: Candidate, result: ActionResult, scores: WarmupScorer
    ) -> None:
        video = str(candidate.video_id)
        if result.status == ActionStatus.UNRESOLVED:
            if candidate.stage is None:
                raise ValueError("missing warm-up stage")
            self.stages.setdefault(video, []).append(
                (candidate.stage, scores.maxima[video])
            )
        else:
            self.outcomes[video] = result.status == ActionStatus.ACCEPTED

    def examples(
        self, normalize: Callable[[FrameScore], float]
    ) -> Iterable[CalibrationExample]:
        # Percentiles preserve order within each description, so only its maximum matters.
        for video, accepted in self.outcomes.items():
            for stage, maxima in self.stages[video]:
                yield CalibrationExample(normalize(maxima), stage, accepted)


def collect_warmup(
    queries: Sequence[str], make_query: WarmupQuery, config: ExecutionConfig
) -> tuple[set[FrameKey], dict[str, CalibrationTrace]]:
    """Run each query once. Even unfinished videos contribute reference frames."""
    frames = set()
    traces = {}
    for index, query in enumerate(queries, 1):
        order, processor = make_query(query)
        scores = WarmupScorer(processor.scorer)
        processor.scorer = scores
        trace = CalibrationTrace()
        result = execute(
            order,
            processor,
            policy=Policy.BUNNY_E,
            config=config,
            observe_action=partial(trace.record, scores=scores),
        )
        if not result.reached_k:
            raise ValueError(f"raw warm-up query {query} did not reach K={config.k}")
        if len(scores.frames) != result.scored_frames:
            raise RuntimeError(
                f"raw warm-up frame manifest does not match work for {query}"
            )
        frames.update(scores.frames)
        traces[query] = trace
        print(
            f"Warm-up {index}/{len(queries)}: {query}, {len(scores.frames):,} frames, "
            f"{len(trace.outcomes)} completed videos",
            flush=True,
        )
    print(f"Frozen reference: {len(frames):,} distinct frames", flush=True)
    return frames, traces


def fit_warmup(
    traces: dict[str, CalibrationTrace],
    normalizer_for: Callable[[str], Callable[[FrameScore], float]],
    *,
    epsilon: float = 1e-6,
) -> tuple[EventualSuccessModel, int]:
    """Normalize recorded evidence without changing the observed outcomes."""
    examples = [
        example
        for query, trace in traces.items()
        for example in trace.examples(normalizer_for(query))
    ]
    return fit_eventual_success(examples, epsilon=epsilon), len(examples)


def fit_rank_prior(
    orders: dict[str, Sequence[str]], traces: dict[str, CalibrationTrace]
) -> dict:
    """Fit Bunny-R's initial acceptance probability on completed warm-up videos."""
    from sklearn.linear_model import LogisticRegression

    features, labels = [], []
    for query, trace in traces.items():
        for rank, video in enumerate(orders[query], start=1):
            if video in trace.outcomes:
                features.append([math.log1p(rank)])
                labels.append(trace.outcomes[video])
    if not labels:
        raise ValueError("no completed warm-up videos")
    if len(set(labels)) == 1:
        return {"kind": "constant", "probability": float(labels[0])}
    model = LogisticRegression(max_iter=1000).fit(features, labels)
    return {
        "kind": "log_rank",
        "intercept": float(model.intercept_[0]),
        "slope": float(model.coef_[0, 0]),
    }


def initial_probability(prior: dict, rank: int, video_count: int) -> float:
    """Estimate acceptance before the first refinement, using one-based rank."""
    if prior["kind"] == "constant":
        return float(prior["probability"])
    if prior["kind"] == "log_rank":
        feature = math.log1p(rank)
    elif prior["kind"] == "rank":
        feature = rank / video_count
    else:
        raise ValueError("expected a rank or constant prior; run calibration again")
    logit = prior["intercept"] + prior["slope"] * feature
    return 1 / (1 + math.exp(-min(max(logit, -700), 700)))


def clip_initial_estimator(
    prior: dict,
    frame_count: Callable[[str], int],
    video_count: int,
    verifier_cost: float,
) -> InitialEstimator:
    """Build Bunny-R's estimate before any CLIP frames have been scored."""

    def estimate(video_id: Hashable, rank: int) -> InitialEstimate:
        return InitialEstimate(
            probability=initial_probability(prior, rank, video_count),
            remaining_cost=remaining_cost(frame_count(str(video_id)), verifier_cost),
        )

    return estimate
