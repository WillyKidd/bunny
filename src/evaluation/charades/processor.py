"""Charades frame selection, verification, and per-stage cost accounting."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from bunny.core import ActionResult, ActionStatus, Candidate
from bunny.operators import FrameScore, FrameScorer, FrameVerifier
from bunny.operators.scoring import EmpiricalReference

from ..clip_stages import FrameHistory, next_refinement, remaining_cost

SPARSE_FRAMES = 2
MIN_FRAME_GAP = 60


def observed_positions(frame_ids: np.ndarray, count: int) -> set[int]:
    """Start near the temporal midpoint, then repeatedly fill the largest gap."""
    if len(frame_ids) == 0:
        raise ValueError("a video must have annotated frames")
    seed = int(np.argmin(np.abs(frame_ids - np.median(frame_ids))))
    selected = {seed}
    distances = np.abs(frame_ids.astype(float) - float(frame_ids[seed]))
    distances[seed] = -1
    while len(selected) < min(count, len(frame_ids)):
        position = int(np.flatnonzero(distances == distances.max())[0])
        selected.add(position)
        distances = np.minimum(distances, np.abs(frame_ids - frame_ids[position]))
        distances[position] = -1
    return selected


def stage_size(stage: str, total: int) -> int:
    if stage == "one_third":
        return max(SPARSE_FRAMES, math.ceil(total / 3))
    if stage == "two_thirds":
        return max(SPARSE_FRAMES, math.ceil(2 * total / 3))
    if stage == "full":
        return total
    raise ValueError(stage)


def _similarity(score: FrameScore) -> float:
    if len(score.values) != 1:
        raise ValueError("Charades expects one CLIP score per frame")
    return score.values[0]


@dataclass(kw_only=True)
class CharadesProcessor:
    """Process one query. Positions index the annotated frame IDs of each video."""

    frame_ids: Mapping[str, np.ndarray]
    reference: EmpiricalReference | None
    scorer: FrameScorer
    verifier: FrameVerifier
    verifier_cost: float
    _history: dict[str, FrameHistory] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.verifier_cost) or self.verifier_cost <= 0:
            raise ValueError("verifier_cost must be positive and finite")

    def cost_to_explore(self, candidates: Sequence[Candidate]) -> float:
        return sum(
            min(SPARSE_FRAMES, len(self.frame_ids[str(c.video_id)])) for c in candidates
        )

    def prepare_exploration(self, candidates: Sequence[Candidate]) -> None:
        """Batch live CLIP work across videos in one exploration action."""
        prefetch = getattr(self.scorer, "prefetch", None)
        if prefetch is None:
            return
        frames = []
        for candidate in candidates:
            video_id = str(candidate.video_id)
            frame_ids = self.frame_ids[video_id]
            frames.extend(
                (video_id, int(frame_ids[position]))
                for position in sorted(observed_positions(frame_ids, SPARSE_FRAMES))
            )
        prefetch(frames)

    def explore(self, candidate: Candidate) -> ActionResult:
        return self._process_stage(candidate, "sparse")

    def refine(self, candidate: Candidate) -> ActionResult:
        return self._process_stage(candidate, next_refinement(candidate.stage))

    def _process_stage(self, candidate: Candidate, stage: str) -> ActionResult:
        video_id = str(candidate.video_id)
        frames = self.frame_ids[video_id]
        count = SPARSE_FRAMES if stage == "sparse" else stage_size(stage, len(frames))
        positions = observed_positions(frames, count)
        frame_ids = [int(frames[p]) for p in sorted(positions)]
        history = self._history.setdefault(video_id, FrameHistory())
        result = history.process_stage(
            video_id,
            frame_ids,
            self.scorer,
            self.verifier,
            frame_score=_similarity,
            min_gap=MIN_FRAME_GAP,
            stage=stage,
            verifier_cost=self.verifier_cost,
        )

        if result.status == ActionStatus.UNRESOLVED:
            remaining = remaining_cost(
                len(frames) - len(history.scores), self.verifier_cost, stage
            )
            # Charades ranks frames by raw similarity and normalizes the maximum.
            best = max(history.scores.values())
            evidence = (
                min(max(self.reference.percentile(best), 1e-6), 1 - 1e-6)
                if self.reference is not None
                else None
            )
            candidate.update(stage, evidence, remaining, score=best)
        else:
            candidate.stage = stage
        return result
