"""Nested V3C1 keyframe stages."""

from __future__ import annotations

import heapq
import math

import numpy as np


def sparse_positions(frame_ids: np.ndarray, fps: float) -> set[int]:
    """Nearest keyframes to a 72-second grid centered at 36 seconds."""
    times = frame_ids.astype(float) / max(fps, 1.0)
    targets = np.arange(36.0, times[-1] + 1e-9, 72.0)
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(
        np.abs(times[left] - targets) <= np.abs(times[right] - targets),
        left,
        right,
    )
    return set(map(int, nearest))


def _temporal_order(frame_ids: np.ndarray, seed: int) -> list[int]:
    """Add the farthest keyframe in the widest remaining temporal gap."""
    size = len(frame_ids)
    heap: list[tuple[float, int, str, int, int]] = []

    def left_edge(right: int) -> None:
        if right > 0:
            heapq.heappush(
                heap, (float(frame_ids[0] - frame_ids[right]), 0, "left", 0, right)
            )

    def right_edge(left: int) -> None:
        if left < size - 1:
            point = size - 1
            heapq.heappush(
                heap,
                (
                    float(frame_ids[left] - frame_ids[point]),
                    point,
                    "right",
                    left,
                    point,
                ),
            )

    def middle(left: int, right: int) -> None:
        if right <= left + 1:
            return
        midpoint = (float(frame_ids[left]) + float(frame_ids[right])) / 2
        point = int(np.searchsorted(frame_ids, midpoint))
        options = [p for p in (point - 1, point) if left < p < right]
        if not options:
            return
        selected = min(
            options,
            key=lambda p: (
                -min(frame_ids[p] - frame_ids[left], frame_ids[right] - frame_ids[p]),
                p,
            ),
        )
        distance = min(
            frame_ids[selected] - frame_ids[left],
            frame_ids[right] - frame_ids[selected],
        )
        heapq.heappush(heap, (-float(distance), selected, "middle", left, right))

    left_edge(seed)
    right_edge(seed)
    result = []
    while heap:
        _, point, kind, left, right = heapq.heappop(heap)
        result.append(point)
        if kind == "left":
            middle(point, right)
        elif kind == "right":
            middle(left, point)
        else:
            middle(left, point)
            middle(point, right)
    return result


def stage_positions(
    frame_ids: np.ndarray, fps: float, sampling_anchor: int
) -> dict[str, set[int]]:
    if len(frame_ids) == 0 or np.any(np.diff(frame_ids) <= 0):
        raise ValueError("keyframes must be nonempty and strictly increasing")
    sparse = sparse_positions(frame_ids, fps)
    seed_matches = np.flatnonzero(frame_ids == sampling_anchor)
    midpoint_seed = (
        int(seed_matches[0]) if len(seed_matches) else (len(frame_ids) - 1) // 2
    )
    if not sparse:
        sparse = {midpoint_seed}
    seed = min(sparse, key=lambda position: (abs(position - midpoint_seed), position))
    temporal = _temporal_order(frame_ids, seed)
    observed = {"sparse": sparse}
    for stage, target in (
        ("one_third", math.ceil(len(frame_ids) / 3)),
        ("two_thirds", math.ceil(2 * len(frame_ids) / 3)),
    ):
        positions = sparse | {seed}
        for position in temporal:
            if len(positions) >= target:
                break
            positions.add(position)
        observed[stage] = positions
    observed["full"] = set(range(len(frame_ids)))
    return observed
