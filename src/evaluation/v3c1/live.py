"""Live CLIP and Qwen operators for V3C1 keyframes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bunny.core import ExecutionResult
from bunny.operators.scoring import ClipEncoder, LiveClipScorer
from bunny.operators.verification import LiveQwenVerifier

from ..timing import QWEN_MODEL, image_url, open_qwen, read_bgr
from .extract import frame_path
from .processor import V3C1Processor

CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


@dataclass
class ModelTime:
    scorer: LiveClipScorer
    verifier: LiveQwenVerifier
    start_clip: float

    def summary(self, result: ExecutionResult) -> dict:
        if (self.scorer.frames_scored, self.verifier.calls) != (
            result.scored_frames,
            result.verifier_calls,
        ):
            raise RuntimeError("Live model calls differ from executed work")
        clip = self.scorer.encoder.model_seconds - self.start_clip
        qwen = self.verifier.model_seconds
        return {
            "clip_seconds": clip,
            "qwen_seconds": qwen,
            "model_seconds": clip + qwen,
        }


@dataclass
class LiveModels:
    """Load CLIP and warm up both models once, outside the timed queries."""

    frames: Path
    encoder: ClipEncoder
    client: object

    @classmethod
    @contextmanager
    def open(cls, frames: Path, device: str, api_base: str) -> Iterator[LiveModels]:
        sample = next(frames.glob("*/*.jpg"), None)
        if sample is None:
            raise ValueError(
                f"No JPEG frames under {frames}; run 'bunny-v3c1 extract-frames' first"
            )
        encoder = ClipEncoder(
            "openai/clip-vit-base-patch32", device, revision=CLIP_REVISION
        )
        with open_qwen(api_base, sample) as client:
            models = cls(frames, encoder, client)
            encoder.images([models.image(sample.parent.name, int(sample.stem))])
            yield models

    def image(self, video: str, frame: int) -> np.ndarray:
        import cv2

        return cv2.cvtColor(
            read_bgr(frame_path(self.frames, video, frame)), cv2.COLOR_BGR2RGB
        )

    def descriptions(self, query: dict) -> np.ndarray:
        return self.encoder.texts([query["text"], *query.get("query_alternatives", [])])

    def scorer(self, description_vectors: np.ndarray) -> LiveClipScorer:
        return LiveClipScorer(self.encoder, description_vectors, self.image)

    def verifier(self, query_text: str) -> LiveQwenVerifier:
        prompt = f"Does this image match '{query_text}'? Answer YES or NO only."
        return LiveQwenVerifier(
            self.client,
            QWEN_MODEL,
            lambda video, frame, score: (
                prompt,
                image_url(frame_path(self.frames, video, frame)),
            ),
        )

    def measure(self, processor: V3C1Processor) -> ModelTime:
        scorer, verifier = processor.scorer, processor.verifier
        assert isinstance(scorer, LiveClipScorer) and isinstance(
            verifier, LiveQwenVerifier
        )
        return ModelTime(scorer, verifier, self.encoder.model_seconds)
