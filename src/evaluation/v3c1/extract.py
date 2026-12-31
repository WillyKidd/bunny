"""Extract codec keyframes and build the live video catalog from V3C1 MP4s."""

from __future__ import annotations

import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def frame_path(root: Path, video: str, frame: int) -> Path:
    return root / video / f"{frame:08d}.jpg"


def _decode(source: Path, frames: Path) -> dict:
    import av
    import cv2

    video = source.stem
    (frames / video).mkdir(parents=True, exist_ok=True)
    indices: set[int] = set()
    with av.open(
        str(source), metadata_encoding="latin-1", metadata_errors="replace"
    ) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.base_rate or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot determine the frame rate of {source}")
        stream.codec_context.skip_frame = "NONKEY"
        for decoded in container.decode(stream):
            if decoded.time is None:
                continue
            frame = max(0, round(decoded.time * fps))
            if frame in indices:
                continue
            indices.add(frame)
            path = frame_path(frames, video, frame)
            if path.is_file():
                continue
            image = decoded.to_ndarray(format="bgr24")
            height, width = image.shape[:2]
            if max(height, width) > 640:
                scale = 640 / max(height, width)
                image = cv2.resize(
                    image,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            temporary = path.with_suffix(".tmp.jpg")
            if not cv2.imwrite(str(temporary), image, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                raise OSError(f"Cannot write {path}")
            temporary.replace(path)
    if not indices:
        raise ValueError(f"No timestamped keyframes found in {source}")
    return {"video_id": video, "fps": fps, "frame_indices": sorted(indices)}


def extract_frames(root: Path, videos_path: Path) -> None:
    sources = sorted([*videos_path.glob("*.mp4"), *videos_path.glob("*/*.mp4")])
    if not sources:
        raise ValueError(f"No V3C1 MP4s found under {videos_path}")
    if len({path.stem for path in sources}) != len(sources):
        raise ValueError(f"Duplicate video IDs under {videos_path}")

    rows = []
    for number, source in enumerate(sources, 1):
        rows.append(_decode(source, root / "frames"))
        if number == 1 or number % 25 == 0 or number == len(sources):
            print(f"Extracted keyframes for {number}/{len(sources)} videos", flush=True)

    path = root / "videos.parquet"
    temporary = path.with_suffix(".tmp.parquet")
    pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
    temporary.replace(path)
