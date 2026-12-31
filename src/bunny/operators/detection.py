"""Prepared and live YOLO11s scoring for an object query."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import perf_counter

import numpy as np

from . import FrameScore

MIN_DETECTION_CONFIDENCE = 0.05


class PreparedYOLOScorer:
    """One best target detection per frame. Missing detections have score zero."""

    def __init__(self, detections: Mapping[tuple[str, int], FrameScore]) -> None:
        self.detections = detections

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]:
        no_detection = FrameScore((0.0,))
        return {
            frame: self.detections.get((video_id, frame), no_detection)
            for frame in frame_ids
        }


class LiveYOLOScorer:
    """Use the highest-confidence target-object proposal in each frame."""

    def __init__(
        self,
        target: str,
        load_image: Callable[[str, int], np.ndarray],
        *,
        model_path: str | Path | None = None,
        device: str = "cuda:0",
        batch_size: int = 1,
        confidence: float = MIN_DETECTION_CONFIDENCE,
        iou: float = 0.7,
        image_size: int = 640,
        half: bool = True,
        model: object | None = None,
    ) -> None:
        if batch_size <= 0 or not 0 <= confidence <= 1:
            raise ValueError("invalid detector batch size or confidence threshold")
        if model is None:
            if model_path is None:
                raise ValueError("provide a model path or a loaded YOLO model")
            from ultralytics import YOLO

            model = YOLO(str(model_path))
            fuse = getattr(model, "fuse", None)
            if callable(fuse):
                fuse()
        self.model = model
        self.target = target
        self.load_image = load_image
        self.device = device
        self.batch_size = batch_size
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.half = bool(half and device.startswith("cuda"))
        if self.half and hasattr(model, "model"):
            model.model.half()
        self._scores: dict[tuple[str, int], FrameScore] = {}
        self.frames_scored = 0
        self.model_seconds = 0.0

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]:
        requested = list(dict.fromkeys(int(frame) for frame in frame_ids))
        missing = [
            frame for frame in requested if (video_id, frame) not in self._scores
        ]
        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset : offset + self.batch_size]
            rgb = [self.load_image(video_id, frame) for frame in batch]
            bgr = [np.ascontiguousarray(image[..., ::-1]) for image in rgb]
            if self.device.startswith("cuda"):
                import torch

                torch.cuda.synchronize(self.device)
            start = perf_counter()
            results = list(
                self.model(
                    bgr,
                    device=self.device,
                    conf=self.confidence,
                    iou=self.iou,
                    imgsz=self.image_size,
                    half=self.half,
                    verbose=False,
                    stream=True,
                )
            )
            if len(results) != len(batch):
                raise ValueError("YOLO returned the wrong number of frames")
            for frame, result in zip(batch, results, strict=True):
                best_score = 0.0
                best_box = None
                for box in result.boxes:
                    label = str(self.model.names[int(box.cls[0].item())])
                    confidence = float(box.conf[0].item())
                    if label == self.target and confidence > best_score:
                        best_score = confidence
                        best_box = tuple(map(int, box.xyxy[0].cpu().numpy()))
                self._scores[(video_id, frame)] = FrameScore((best_score,), best_box)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)
            self.model_seconds += perf_counter() - start
            self.frames_scored += len(batch)
        return {frame: self._scores[(video_id, frame)] for frame in requested}
