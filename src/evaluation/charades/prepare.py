"""Build the resumable Charades embedding cache, before any queries run."""

import json
from pathlib import Path

import numpy as np

from bunny.operators.scoring import ClipEncoder

from ..runner import write_json
from .data import annotated_frames, load_frame


def prepare_embeddings(
    *,
    annotations_db: Path,
    frames: Path,
    output: Path,
    clip_model: str,
    device: str,
    batch_size: int,
    limit_videos: int | None,
    force: bool,
) -> None:
    if batch_size <= 0:
        raise ValueError("batch-size must be positive")
    frame_ids = annotated_frames(annotations_db)
    video_ids = sorted(frame_ids)[:limit_videos]
    if not video_ids:
        raise ValueError("annotation database has no videos")
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("clip_model") != clip_model and not force:
            raise ValueError("existing cache uses a different CLIP model; use --force")
    (output / "videos").mkdir(parents=True, exist_ok=True)
    pending = [
        video_id
        for video_id in video_ids
        if force or not (output / "videos" / f"{video_id}.npz").exists()
    ]
    print(
        f"Charades: {len(video_ids)} videos, {len(pending)} need embeddings", flush=True
    )
    if pending:
        encoder = ClipEncoder(clip_model, device)
        for number, video_id in enumerate(pending, 1):
            ids = frame_ids[video_id]
            vectors = []
            for start in range(0, len(ids), batch_size):
                images = [
                    load_frame(frames, video_id, fid)
                    for fid in ids[start : start + batch_size]
                ]
                vectors.append(encoder.images(images))
            path = output / "videos" / f"{video_id}.npz"
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                frame_ids=np.asarray(ids, dtype=np.int64),
                vectors=np.vstack(vectors),
            )
            temporary.replace(path)
            if number % 25 == 0 or number == len(pending):
                print(
                    f"Prepared {number}/{len(pending)} pending videos ({len(video_ids) - len(pending) + number}/{len(video_ids)} total)",
                    flush=True,
                )
    write_json(
        output / "manifest.json",
        {
            "format": "bunny-charades-embeddings-v1",
            "clip_model": clip_model,
            "annotations_db": str(annotations_db),
            "video_count": len(video_ids),
            "frame_counts": {
                video_id: len(frame_ids[video_id]) for video_id in video_ids
            },
            "complete_collection": len(video_ids) == 9601 and limit_videos is None,
        },
    )
