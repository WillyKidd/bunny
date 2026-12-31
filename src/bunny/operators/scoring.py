"""CLIP frame scoring and fixed-reference normalization.

The scorer returns raw similarities. Each workload retains its own fixed
reference and turns those similarities into the evidence used by Bunny.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from time import perf_counter
from typing import TYPE_CHECKING

from . import FrameScore

if TYPE_CHECKING:
    import numpy as np


CLIP_BATCH_SIZE = 64


def _query_matrix(vectors: np.ndarray) -> np.ndarray:
    """One row per query description, including single-description queries."""
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("query vectors must be a nonempty matrix")
    return matrix


class EmpiricalReference:
    """Fixed score ruler; query-time frames never change the reference."""

    def __init__(self, scores: Iterable[float]) -> None:
        self._scores = tuple(sorted(float(score) for score in scores))
        if not self._scores or not all(math.isfinite(score) for score in self._scores):
            raise ValueError("reference scores must be nonempty and finite")

    def percentile(self, score: float) -> float:
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        return bisect_right(self._scores, score) / len(self._scores)


class ClipEncoder:
    """CLIP image/text encoder shared by preparation and live scoring."""

    def __init__(
        self, model_name: str, device: str, *, revision: str | None = None
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(
            model_name, use_fast=False, revision=revision
        )
        self.model = (
            CLIPModel.from_pretrained(model_name, revision=revision).to(device).eval()
        )
        self.model_seconds = 0.0

    def images(self, images: list[object]) -> np.ndarray:
        import numpy as np

        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        start = perf_counter()
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            vectors = self.model.get_image_features(**inputs)
        result = vectors.detach().float().cpu().numpy()
        result /= np.linalg.norm(result, axis=1, keepdims=True) + 1e-12
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        self.model_seconds += perf_counter() - start
        return result

    def texts(self, texts: list[str]) -> np.ndarray:
        import numpy as np

        inputs = self.processor(
            text=texts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        with self.torch.inference_mode():
            vectors = self.model.get_text_features(**inputs)
        result = vectors.detach().float().cpu().numpy()
        return result / (np.linalg.norm(result, axis=1, keepdims=True) + 1e-12)


class PreparedClipScorer:
    """Score requested embeddings in frame-ID order, for one or more descriptions."""

    def __init__(
        self,
        query_vectors: np.ndarray,
        load_embeddings: Callable[[str, Sequence[int]], np.ndarray],
    ) -> None:
        self.query_vectors = _query_matrix(query_vectors)
        self.load_embeddings = load_embeddings

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]:
        requested = list(dict.fromkeys(frame_ids))
        if not requested:
            return {}
        vectors = self.load_embeddings(video_id, requested)
        similarities = vectors @ self.query_vectors.T
        return {
            frame: FrameScore(tuple(map(float, scores)))
            for frame, scores in zip(requested, similarities, strict=True)
        }


class LiveClipScorer:
    """Embed only reached images, batching within each stage action."""

    def __init__(
        self,
        encoder: ClipEncoder,
        query_vectors: np.ndarray,
        load_image: Callable[[str, int], object],
        *,
        batch_size: int = CLIP_BATCH_SIZE,
    ) -> None:
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 1
        ):
            raise ValueError("batch size must be a positive integer")
        self.encoder = encoder
        self.query_vectors = _query_matrix(query_vectors)
        self.load_image = load_image
        self.batch_size = batch_size
        self._scores: dict[tuple[str, int], FrameScore] = {}
        self.frames_scored = 0

    def prefetch(self, frames: Sequence[tuple[str, int]]) -> None:
        """Score all reached frames, batching across video boundaries."""
        missing = [
            (video, frame)
            for video, frame in dict.fromkeys(frames)
            if (video, frame) not in self._scores
        ]
        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset : offset + self.batch_size]
            images = [self.load_image(video, frame) for video, frame in batch]
            similarities = self.encoder.images(images) @ self.query_vectors.T
            for key, values in zip(batch, similarities, strict=True):
                self._scores[key] = FrameScore(tuple(map(float, values)))
            self.frames_scored += len(batch)

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]:
        requested = list(dict.fromkeys(int(frame) for frame in frame_ids))
        self.prefetch([(video_id, frame) for frame in requested])
        return {frame: self._scores[(video_id, frame)] for frame in requested}
