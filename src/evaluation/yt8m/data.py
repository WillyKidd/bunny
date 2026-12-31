"""Prepared 1 FPS frames, upstream orders and query-specific model outputs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from bunny.operators import FrameScore
from bunny.operators.detection import MIN_DETECTION_CONFIDENCE

from ..config import load_config
from ..upstream import load_orders, order_for_query

DATA = Path(__file__).with_name("data")
FRAME_GROUPS = 15


@dataclass(frozen=True)
class Video:
    """Interleaved groups cover the timeline once, in processing order."""

    groups: tuple[tuple[int, ...], ...]

    @classmethod
    def from_frames(cls, frames: tuple[int, ...]) -> Video:
        if not frames or tuple(sorted(set(frames))) != frames or frames[0] < 0:
            raise ValueError("Expected strictly increasing frame indices")
        return cls(
            tuple(frames[offset::FRAME_GROUPS] for offset in range(FRAME_GROUPS))
        )

    @property
    def frame_count(self) -> int:
        return sum(map(len, self.groups))


@dataclass(frozen=True)
class ObjectQuery:
    target: str
    order: tuple[str, ...]
    detections: dict[tuple[str, int], FrameScore]
    judgments: dict[tuple[str, int], bool]


class YouTube8MData:
    """Load the collection once and read just one object's rows at a time."""

    def __init__(self, root: Path, orders_path: Path, *, allow_subset: bool = False):
        self.root = root
        self.config = load_config(root, DATA / "config.json")
        self.videos: dict[str, Video] = {}
        with (root / "videos.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                video = row["video_id"]
                if video in self.videos:
                    raise ValueError(f"Duplicate video: {video}")
                frames = tuple(map(int, row["frame_indices"].split()))
                self.videos[video] = Video.from_frames(frames)

        self.order_name = orders_path.stem
        self.orders = load_orders(orders_path, self.videos, allow_subset=allow_subset)

    def query(self, target: str, *, query_id: str) -> ObjectQuery:
        order = order_for_query(self.orders, query_id)
        filters = [("query", "=", target)]
        detections = {}
        for row in pq.read_table(
            self.root / "detections.parquet", filters=filters
        ).to_pylist():
            key = row["video_id"], row["frame_idx"]
            confidence = row["confidence"]
            if key in detections or not MIN_DETECTION_CONFIDENCE <= confidence <= 1:
                raise ValueError(f"Invalid {target} detection: {key}")
            box = row["x1"], row["y1"], row["x2"], row["y2"]
            detections[key] = FrameScore((confidence,), box)

        judgments = {}
        for row in pq.read_table(
            self.root / "judgments.parquet", filters=filters
        ).to_pylist():
            key = row["video_id"], row["frame_idx"]
            if (
                key not in detections
                or key in judgments
                or not isinstance(row["accepted"], bool)
            ):
                raise ValueError(f"Invalid {target} judgment: {key}")
            judgments[key] = row["accepted"]

        return ObjectQuery(target, tuple(order), detections, judgments)
