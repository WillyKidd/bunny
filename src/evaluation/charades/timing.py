"""Measure CLIP only. Action Genome supplies outcomes without a live verifier."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np

from bunny.core import ExecutionResult
from bunny.operators.scoring import CLIP_BATCH_SIZE, ClipEncoder, LiveClipScorer

from .data import CharadesData, load_frame
from .processor import CharadesProcessor

# Fixed A40, 64-image-batch profile used to price a verifier call in the paper.
CLIP_UNIT_SECONDS = 0.0312865939795301


@dataclass
class Measurement:
    scorer: LiveClipScorer
    start_seconds: float
    verifier_cost: float

    def summary(self, result: ExecutionResult) -> dict:
        if self.scorer.frames_scored != result.scored_frames:
            raise RuntimeError("live CLIP work differs from charged scoring work")
        clip = self.scorer.encoder.model_seconds - self.start_seconds
        simulated = result.verifier_calls * self.verifier_cost * CLIP_UNIT_SECONDS
        return {
            "clip_model_seconds": clip,
            "simulated_verifier_seconds": simulated,
            "calibrated_model_seconds": clip + simulated,
            "live_clip_frames": self.scorer.frames_scored,
        }


@dataclass
class Timing:
    encoder: ClipEncoder
    frames: Path

    def warm_up(self, data: CharadesData) -> None:
        samples = (
            load_frame(self.frames, video_id, int(frame))
            for video_id in data.video_ids
            for frame in data.frame_ids[video_id]
        )
        self.encoder.images(list(islice(samples, CLIP_BATCH_SIZE)))

    def scorer(self, vector: np.ndarray) -> LiveClipScorer:
        return LiveClipScorer(self.encoder, vector, partial(load_frame, self.frames))

    def measure(self, processor: CharadesProcessor) -> Measurement:
        scorer = processor.scorer
        assert isinstance(scorer, LiveClipScorer)
        return Measurement(scorer, self.encoder.model_seconds, processor.verifier_cost)
