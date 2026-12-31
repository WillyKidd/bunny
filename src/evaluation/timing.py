"""Live inference on the frames selected by a prepared evaluation."""

from __future__ import annotations

import base64
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from bunny.core import ExecutionResult
from bunny.operators import FrameScore, FrameScorer
from bunny.operators.detection import LiveYOLOScorer
from bunny.operators.scoring import LiveClipScorer
from bunny.operators.verification import LiveQwenVerifier, TimedVerifier

if TYPE_CHECKING:
    import numpy as np

QWEN_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


@dataclass
class TimedScorer:
    """Run live scoring on the requested frames and return the prepared scores."""

    prepared: FrameScorer
    live: LiveClipScorer | LiveYOLOScorer

    def prefetch(self, frames: Sequence[tuple[str, int]]) -> None:
        if isinstance(self.live, LiveClipScorer):
            self.live.prefetch(frames)

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]:
        self.live.score_frames(video_id, frame_ids)
        return self.prepared.score_frames(video_id, frame_ids)


def read_bgr(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read frame: {path}")
    return image


def image_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )


@contextmanager
def open_qwen(api_base: str, sample: Path) -> Iterator[object]:
    """Warm the server once, before creating any per-method counters."""
    from openai import OpenAI

    with OpenAI(
        base_url=api_base, api_key="EMPTY", timeout=120, max_retries=0
    ) as client:
        url = image_url(sample)
        warmup = LiveQwenVerifier(
            client,
            QWEN_MODEL,
            lambda _, i, score: (f"Warm-up request {i}. Answer NO only.", url),
        )
        for index in range(10):
            warmup.verify("", index, FrameScore((0.0,)))
        yield client


@dataclass
class QwenMeasurement:
    """Record scoring and verification separately for a single method."""

    scorer: LiveClipScorer | LiveYOLOScorer
    verifier: TimedVerifier
    _start: float = field(init=False)

    def __post_init__(self) -> None:
        # CLIP reuses an encoder across methods. YOLO has a fresh counter.
        self._start = self._seconds()

    def _seconds(self) -> float:
        if isinstance(self.scorer, LiveClipScorer):
            return self.scorer.encoder.model_seconds
        return self.scorer.model_seconds

    def summary(self, result: ExecutionResult) -> dict:
        qwen = self.verifier.live
        if (self.scorer.frames_scored, qwen.calls) != (
            result.scored_frames,
            result.verifier_calls,
        ):
            raise RuntimeError("Timed model calls differ from executed work")
        key = (
            "clip_seconds"
            if isinstance(self.scorer, LiveClipScorer)
            else "yolo_seconds"
        )
        seconds = self._seconds() - self._start
        return {
            key: seconds,
            "qwen_seconds": qwen.model_seconds,
            "model_seconds": seconds + qwen.model_seconds,
            "qwen_cached_agreements": self.verifier.agreements,
        }
