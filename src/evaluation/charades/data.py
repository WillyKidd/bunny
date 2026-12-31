"""Charades frame metadata, embeddings, and Action Genome annotations."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from bunny.operators import FrameScore

CLIP_MODEL = "openai/clip-vit-large-patch14-336"


@dataclass
class CharadesData:
    """Collection metadata shared by all queries. Frame embeddings are read on demand."""

    prepared: Path | None
    annotations_db: InitVar[Path | None] = None
    clip_model: str = field(init=False)
    complete_collection: bool = field(init=False)
    frame_ids: dict[str, np.ndarray] = field(init=False)
    video_ids: list[str] = field(init=False)

    def __post_init__(self, annotations_db: Path | None) -> None:
        if self.prepared is None:
            if annotations_db is None:
                raise ValueError("live Charades requires an annotation database")
            self.clip_model = CLIP_MODEL
            self.frame_ids = {
                video: np.asarray(frames, dtype=np.int64)
                for video, frames in annotated_frames(annotations_db).items()
            }
            self.video_ids = sorted(self.frame_ids)
            self.complete_collection = len(self.video_ids) == 9601
            return
        manifest = json.loads((self.prepared / "manifest.json").read_text())
        if manifest["format"] != "bunny-charades-embeddings-v1":
            raise ValueError("unsupported preparation format")
        self.clip_model = manifest["clip_model"]
        self.complete_collection = manifest["complete_collection"]
        counts = manifest["frame_counts"]
        self.video_ids = sorted(counts)
        self.frame_ids = {}
        for video_id in self.video_ids:
            with np.load(self.prepared / "videos" / f"{video_id}.npz") as data:
                frames = data["frame_ids"].astype(np.int64)
                if (
                    not len(frames)
                    or len(frames) != counts[video_id]
                    or np.any(np.diff(frames) <= 0)
                ):
                    raise ValueError(f"invalid annotated frame IDs for {video_id}")
                self.frame_ids[video_id] = frames

    @cached_property
    def query_vectors(self) -> dict[str, np.ndarray]:
        if self.prepared is None:
            return {}
        path = self.prepared / "query_vectors.npz"
        if not path.exists():
            return {}
        with np.load(path) as data:
            return dict(data)

    def embeddings(self, video_id: str, frame_ids: Sequence[int]) -> np.ndarray:
        if self.prepared is None:
            raise ValueError("no prepared frame embeddings; use live CLIP")
        frames = self.frame_ids[video_id]
        positions = np.searchsorted(frames, frame_ids)
        if np.any(positions == len(frames)) or np.any(frames[positions] != frame_ids):
            raise ValueError(f"missing prepared CLIP frames for {video_id}")
        with np.load(self.prepared / "videos" / f"{video_id}.npz") as data:
            return data["vectors"][positions].astype(np.float32, copy=False)

    def reference_embeddings(
        self,
        keys: Sequence[tuple[str, int]],
        load: Callable[[str, Sequence[int]], np.ndarray] | None = None,
    ) -> np.ndarray:
        load = load or self.embeddings
        by_video: dict[str, list[int]] = {}
        for video, frame in keys:
            by_video.setdefault(video, []).append(frame)
        return np.vstack([load(video, frames) for video, frames in by_video.items()])


def load_frame(frames: Path, video_id: str, frame_id: int):
    from PIL import Image

    with Image.open(frames / f"{video_id}.mp4" / f"{frame_id:06d}.png") as image:
        return image.convert("RGB")


def annotated_frames(database: Path) -> dict[str, list[int]]:
    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        rows = connection.execute(
            "SELECT vname, list(fid ORDER BY fid) AS frames "
            "FROM charades_metadata GROUP BY vname ORDER BY vname"
        ).fetchall()
    finally:
        connection.close()
    return {str(name): list(map(int, frames)) for name, frames in rows}


def positive_frames(database: Path, query: dict) -> dict[str, set[int]]:
    import duckdb

    connection = duckdb.connect(str(database), read_only=True)
    try:
        connection.execute(
            "CREATE TEMP VIEW person_relations AS "
            "SELECT DISTINCT r.vid, r.fid, r.oid1 AS person_oid, "
            "r.oid2 AS object_oid, r.rname, o.oname "
            "FROM charades_relationships r "
            "JOIN charades_objects p ON r.vid=p.vid AND r.fid=p.fid AND r.oid1=p.oid "
            "JOIN charades_objects o ON r.vid=o.vid AND r.fid=o.fid AND r.oid2=o.oid "
            "WHERE p.oname='person'"
        )
        predicates = query["predicates"]
        joins = " ".join(
            f"JOIN person_relations p{i} ON p0.vid=p{i}.vid "
            f"AND p0.fid=p{i}.fid AND p0.person_oid=p{i}.person_oid "
            + (
                f"AND p0.object_oid=p{i}.object_oid "
                if query["binding"] == "same_target"
                else ""
            )
            for i in range(1, len(predicates))
        )
        conditions = " AND ".join(
            f"p{i}.rname=? AND p{i}.oname=?" for i in range(len(predicates))
        )
        parameters = [name for pair in predicates for name in pair]
        rows = connection.execute(
            f"SELECT DISTINCT m.vname, p0.fid FROM person_relations p0 {joins} "
            f"JOIN charades_metadata m ON p0.vid=m.vid AND p0.fid=m.fid WHERE {conditions}",
            parameters,
        ).fetchall()
    finally:
        connection.close()
    result: dict[str, set[int]] = {}
    for video_id, frame in rows:
        result.setdefault(str(video_id), set()).add(int(frame))
    return result


@dataclass
class AnnotationVerifier:
    """Use Action Genome membership for each charged verifier call."""

    positives: Mapping[str, set[int]]

    def verify(self, video_id: str, frame_id: int, score: FrameScore) -> bool:
        return frame_id in self.positives.get(video_id, ())
