"""V3C1 collection data and query-specific ordering and score references."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from bunny.operators import FrameScore
from bunny.operators.scoring import EmpiricalReference

from ..calibration import (
    WARMUP_REFERENCE_FILE,
    load_reference_frames,
    save_reference_frames,
)
from ..config import load_config
from ..queries import QueryRegistry
from ..upstream import load_orders, order_for_query

DATA = Path(__file__).with_name("data")
DEFAULT_ORDERS = DATA / "upstream_order" / "one_frame.parquet"


@dataclass(frozen=True)
class Video:
    video_id: str
    fps: float
    frame_ids: np.ndarray
    sampling_anchor: int

    def frame_position(self, frame_idx: int) -> int:
        position = int(np.searchsorted(self.frame_ids, frame_idx))
        if position == len(self.frame_ids) or self.frame_ids[position] != frame_idx:
            raise ValueError(f"unknown frame: ({self.video_id}, {frame_idx})")
        return position


@dataclass
class V3C1Data:
    """Collection metadata and any prepared inputs needed by this run."""

    root: Path
    orders_path: Path
    live: bool = False
    config: dict = field(init=False)
    videos: dict[str, Video] = field(init=False)
    judgments_by_query: dict[str, dict[tuple[str, int], bool]] = field(
        default_factory=dict, init=False
    )
    text_embeddings: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    orders: dict[str, list[str]] = field(init=False)
    _embeddings: dict[str, np.ndarray] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.config = load_config(self.root, DATA / "config.json")
        if self.config.get("format", "bunny-v3c1-v1") != "bunny-v3c1-v1":
            raise ValueError("unsupported V3C1 data format")
        if self.config.get("reference_mode", "warmup") != "warmup":
            raise ValueError("run calibration with the warm-up reference")
        if self.live:
            self.videos = load_live_catalog(self.root / "videos.parquet")
        else:
            self.videos, bounds = load_prepared_catalog(self.root)
        if self.live and self.orders_path == DEFAULT_ORDERS:
            self.orders = {
                q: [video for video in order if video in self.videos]
                for q, order in load_orders(DEFAULT_ORDERS, None).items()
            }
        else:
            self.orders = load_orders(self.orders_path, self.videos)
        if self.live:
            return

        frame_embeddings = np.load(self.root / "vectors.npy", mmap_mode="r")
        if frame_embeddings.ndim != 2 or frame_embeddings.dtype not in (
            np.float16,
            np.float32,
        ):
            raise ValueError("vectors.npy must be a float16 or float32 matrix")
        frame_count = sum(len(video.frame_ids) for video in self.videos.values())
        if frame_count != len(frame_embeddings):
            raise ValueError("frames.csv and vectors.npy have different row counts")
        self._embeddings = {
            video_id: frame_embeddings[start:end]
            for video_id, (start, end) in bounds.items()
        }

        with np.load(self.root / "text_vectors.npz") as embeddings:
            self.text_embeddings = dict(embeddings)
        self.judgments_by_query = self._load_judgments(self.root / "judgments.jsonl")

    @cached_property
    def queries(self) -> QueryRegistry:
        path = self.root / "queries.json"
        if path.exists():
            return QueryRegistry.load(path)
        registry = QueryRegistry.load(Path(__file__).with_name("data") / "queries.json")
        if "warmup_queries" in self.config or "evaluation_queries" in self.config:
            # Existing prepared bundles stored the query lists in config.json.
            texts = self.config.get("query_texts", {})

            def entry(key: str) -> dict:
                query_id = registry.input_ids.get(key, key)
                query = registry.entries.get(query_id, {})
                return {
                    **query,
                    "id": query_id,
                    "text": texts.get(key, query.get("text", "")),
                }

            return QueryRegistry.from_lists(
                [entry(str(key)) for key in self.config.get("warmup_queries", [])],
                [entry(str(key)) for key in self.config.get("evaluation_queries", [])],
            )
        return registry

    def query_text(self, query: str) -> str:
        return self.queries.entries.get(query, {}).get("text", "")

    @property
    def calibration_path(self) -> Path:
        return self.root / (
            "live_calibration.json" if self.live else "calibration.json"
        )

    @property
    def reference_path(self) -> Path:
        if self.live:
            return self.calibration_path.with_suffix(".reference.npy")
        return self.root / WARMUP_REFERENCE_FILE

    def reference_digest(self) -> str:
        if not self.reference_path.exists():
            raise ValueError(
                "missing score reference; run 'bunny-v3c1 calibrate' first"
            )
        return hashlib.sha256(self.reference_path.read_bytes()).hexdigest()

    def save_reference(
        self,
        frames: set[tuple[str, int]],
        load: Callable[[str, Sequence[int]], np.ndarray] | None = None,
    ) -> None:
        if not frames:
            raise ValueError("expected a nonempty warm-up reference")
        if load is None:
            save_reference_frames(self.reference_path, frames)
        else:
            by_video: dict[str, list[int]] = {}
            for video_id, frame in sorted(frames):
                by_video.setdefault(video_id, []).append(frame)
            temporary = self.reference_path.with_suffix(".tmp.npy")
            vectors = np.vstack([load(video, ids) for video, ids in by_video.items()])
            np.save(temporary, vectors)
            temporary.replace(self.reference_path)
        self.__dict__.pop("reference_embeddings", None)

    @cached_property
    def reference_embeddings(self) -> np.ndarray:
        """Load the frozen reference only for normalized scoring."""
        path = self.reference_path
        if not path.exists():
            raise ValueError(
                "missing score reference; run 'bunny-v3c1 calibrate' first"
            )
        if self.live:
            return np.load(path, mmap_mode="r")
        return np.asarray(
            [
                self._embeddings[video_id][self.videos[video_id].frame_position(frame)]
                for video_id, frame in sorted(load_reference_frames(path))
            ],
            dtype=np.float32,
        )

    def _load_judgments(self, path: Path) -> dict[str, dict[tuple[str, int], bool]]:
        by_query: dict[str, dict[tuple[str, int], bool]] = {}
        aliases = self.queries.input_ids
        with path.open() as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("error") or any(
                    self.config.get(field) is not None
                    and row.get(field) != self.config[field]
                    for field in ("model", "prompt_version")
                ):
                    continue
                query_key = str(row["query"])
                query_id = aliases.get(query_key, query_key)
                key = (str(row["video_id"]), int(row["frame_idx"]))
                accepted = row["accepted"]
                if not isinstance(accepted, bool):
                    raise TypeError(f"non-boolean judgment: {(query_id, *key)}")
                results = by_query.setdefault(query_id, {})
                if key in results and results[key] != accepted:
                    raise ValueError(f"conflicting judgments: {(query_id, *key)}")
                results[key] = accepted
        return by_query

    def embeddings(self, video_id: str, frame_ids: Sequence[int]) -> np.ndarray:
        video = self.videos[video_id]
        positions = [video.frame_position(frame) for frame in frame_ids]
        return self._embeddings[video_id][positions].astype(np.float32, copy=False)

    def description_vectors(self, query_id: str) -> np.ndarray:
        key = query_id
        if f"{key}__descriptions" not in self.text_embeddings:
            key = self.queries.entries.get(query_id, {}).get("cache_key", query_id)
        try:
            descriptions = np.asarray(
                self.text_embeddings[f"{key}__descriptions"], dtype=np.float32
            )
        except KeyError as error:
            raise ValueError(f"missing CLIP text embeddings for {query_id}") from error
        dimension = next(iter(self._embeddings.values())).shape[1]
        if (
            descriptions.ndim != 2
            or not len(descriptions)
            or descriptions.shape[1] != dimension
        ):
            raise ValueError(f"wrong CLIP text embedding dimensions for {query_id}")
        return descriptions


def load_live_catalog(path: Path) -> dict[str, Video]:
    if not path.is_file():
        raise ValueError(
            "Missing videos.parquet; run 'bunny-v3c1 extract-frames' first"
        )
    videos = {}
    for row in pq.read_table(path).to_pylist():
        video, fps = row["video_id"], row["fps"]
        frames = np.asarray(row["frame_indices"], dtype=np.int64)
        if video in videos or not len(frames) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid live frame metadata for {video}")
        anchor = int(frames[(len(frames) - 1) // 2])
        videos[video] = Video(video, fps, frames, anchor)
    if not videos:
        raise ValueError(f"Empty video catalog: {path}")
    return videos


def load_prepared_catalog(
    root: Path,
) -> tuple[dict[str, Video], dict[str, tuple[int, int]]]:
    """Read keyframe metadata and its row ranges in a prepared embedding matrix."""
    frames: list[int] = []
    bounds: dict[str, tuple[int, int]] = {}
    with (root / "frames.csv").open(newline="") as source:
        for row_number, row in enumerate(csv.DictReader(source)):
            video = row["video_id"]
            frame = int(row["frame_idx"])
            start, end = bounds.get(video, (row_number, row_number))
            if end != row_number or (start != end and frame <= frames[-1]):
                raise ValueError(
                    f"frame IDs for {video} must be contiguous and increasing"
                )
            bounds[video] = (start, row_number + 1)
            frames.append(frame)

    frame_ids = np.asarray(frames, dtype=np.int64)
    videos: dict[str, Video] = {}
    with (root / "videos.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            video = row["video_id"]
            if video in videos or video not in bounds:
                raise ValueError(f"duplicate or unknown video: {video}")
            fps = float(row["fps"])
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"invalid fps for {video}")
            start, end = bounds[video]
            anchor = int(row.get("sampling_anchor") or row["ordering_frame"])
            videos[video] = Video(video, fps, frame_ids[start:end], anchor)
    if not videos or videos.keys() != bounds.keys():
        raise ValueError("videos.csv must describe every video in frames.csv")
    return videos, bounds


@dataclass
class QueryScores:
    """One query's upstream order and fixed reference for each description."""

    data: V3C1Data
    query_id: str
    raw: bool = False
    references: tuple[EmpiricalReference, ...] = field(init=False)
    description_vectors: np.ndarray | None = None
    upstream_video_ids: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.query_id = self.data.queries.input_ids.get(self.query_id, self.query_id)
        descriptions = self.description_vectors
        if descriptions is None:
            descriptions = self.data.description_vectors(self.query_id)
        self.description_vectors = descriptions
        if self.raw:
            self.references = ()
        else:
            similarities = self.data.reference_embeddings @ descriptions.T
            self.references = tuple(
                EmpiricalReference(column) for column in similarities.T
            )
        self.upstream_video_ids = order_for_query(self.data.orders, self.query_id)

    def percentile(self, score: FrameScore) -> float:
        """Normalize each description separately before taking the maximum."""
        if not self.references:
            raise ValueError("raw scores have no percentile reference")
        if len(score.values) != len(self.references):
            raise ValueError("wrong number of V3C1 query-description scores")
        return max(
            reference.percentile(value)
            for reference, value in zip(self.references, score.values, strict=True)
        )
