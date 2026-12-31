"""Run batch-one YOLO and Qwen on exactly the frames reached by Bunny."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bunny.operators import FrameScore
from bunny.operators.detection import LiveYOLOScorer
from bunny.operators.verification import LiveQwenVerifier, TimedVerifier

from ..timing import QWEN_MODEL, QwenMeasurement, TimedScorer, open_qwen, read_bgr
from .processor import YouTube8MProcessor

PROMPT = (
    "Target object: {target}. Does this frame clearly contain at least one instance "
    "of the target object? Do not infer the object only from surrounding context. "
    "The red box is a detector proposal, and the right panel is an enlarged view of "
    "that proposal. Answer YES or NO only."
)


def verification_image(frame: np.ndarray, box: tuple[int, int, int, int]) -> str:
    """Original Qwen input: outlined proposal and padded crop side by side."""
    import cv2

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0, x1), min(width - 1, x2)))
    y1, y2 = sorted((max(0, y1), min(height - 1, y2)))
    dx, dy = max(8, int(0.15 * (x2 - x1))), max(8, int(0.15 * (y2 - y1)))
    crop = frame[max(0, y1 - dy) : y2 + dy, max(0, x1 - dx) : x2 + dx]
    if not crop.size:
        crop = frame
    scale = height / crop.shape[0]
    crop_width = min(width, max(1, int(crop.shape[1] * scale)))
    crop = cv2.resize(crop, (crop_width, height))
    annotated = frame.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 4)
    gap = np.full((height, 12, 3), 255, dtype=np.uint8)
    image = np.concatenate([annotated, gap, crop], axis=1)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Cannot encode Qwen input")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


@dataclass
class Timing:
    frames: Path
    device: str
    model: object
    client: object

    @classmethod
    @contextmanager
    def open(
        cls, frames: Path, weights: Path, device: str, api_base: str
    ) -> Iterator[Timing]:
        paths = sorted(frames.glob("*/*.jpg"))
        if not paths:
            raise ValueError(f"No JPEG frames under {frames}")
        samples = [paths[i] for i in np.linspace(0, len(paths) - 1, 128, dtype=int)]
        warm = LiveYOLOScorer(
            "",
            lambda _, i: read_bgr(samples[i])[:, :, ::-1],
            model_path=weights,
            device=device,
        )
        warm.score_frames("", range(len(samples)))
        with open_qwen(api_base, samples[0]) as client:
            yield cls(frames, device, warm.model, client)

    def _frame(self, video: str, frame: int) -> np.ndarray:
        return read_bgr(self.frames / video / f"{frame:06d}.jpg")

    def attach(self, processor: YouTube8MProcessor, target: str) -> QwenMeasurement:
        def request(video: str, frame: int, score: FrameScore) -> tuple[str, str]:
            if score.proposal_box is None:
                raise ValueError("Missing bounding box for Qwen verification")
            url = verification_image(self._frame(video, frame), score.proposal_box)
            return PROMPT.format(target=target), url

        # Each method gets its own score cache and counters, not a fresh model.
        detector = LiveYOLOScorer(
            target,
            lambda video, frame: self._frame(video, frame)[:, :, ::-1],
            device=self.device,
            model=self.model,
        )
        verifier = TimedVerifier(
            processor.verifier, LiveQwenVerifier(self.client, QWEN_MODEL, request)
        )
        processor.scorer = TimedScorer(processor.scorer, detector)
        processor.verifier = verifier
        return QwenMeasurement(detector, verifier)
