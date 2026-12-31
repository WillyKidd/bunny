"""V3C1 keyframe selection and per-stage cost accounting."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from bunny.core import ActionResult, ActionStatus, Candidate
from bunny.operators import FrameScore, FrameScorer, FrameVerifier

from ..clip_stages import FrameHistory, next_refinement, remaining_cost
from .data import Video
from .stages import stage_positions


def raw_similarity(score: FrameScore) -> float:
    """Only the original description guides warm-up decisions."""
    return score.values[0]


@dataclass(kw_only=True)
class V3C1Processor:
    """Apply the keyframe stages for one query and one execution policy."""

    videos: Mapping[str, Video]
    normalize_score: Callable[[FrameScore], float] | None
    scorer: FrameScorer
    verifier: FrameVerifier
    verifier_cost: float
    _stages: dict[str, dict[str, set[int]]] = field(default_factory=dict, init=False)
    _history: dict[str, FrameHistory] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.verifier_cost) or self.verifier_cost <= 0:
            raise ValueError("verifier cost must be positive and finite")

    def positions(self, video_id: str) -> dict[str, set[int]]:
        if video_id not in self._stages:
            video = self.videos[video_id]
            self._stages[video_id] = stage_positions(
                video.frame_ids, video.fps, video.sampling_anchor
            )
        return self._stages[video_id]

    def cost_to_explore(self, candidates: Sequence[Candidate]) -> float:
        return float(
            sum(
                len(self.positions(str(item.video_id))["sparse"]) for item in candidates
            )
        )

    def _frame_ids(self, video_id: str, stage: str) -> list[int]:
        frames = self.videos[video_id].frame_ids
        stages = self.positions(video_id)
        if stage == "one_third":
            # Bunny-R starts directly at 1/3. Its first batch concatenates
            # the sparse frames and the additional frames, with no probe step.
            positions = sorted(stages["sparse"]) + sorted(
                stages[stage] - stages["sparse"]
            )
        else:
            positions = sorted(stages[stage])
        return [int(frames[p]) for p in positions]

    def prepare_exploration(self, candidates: Sequence[Candidate]) -> None:
        """Batch live scoring across videos, never across execution steps."""
        prefetch = getattr(self.scorer, "prefetch", None)
        if prefetch is not None:
            prefetch(
                [
                    (str(item.video_id), frame)
                    for item in candidates
                    for frame in self._frame_ids(str(item.video_id), "sparse")
                ]
            )

    def explore(self, candidate: Candidate) -> ActionResult:
        return self._process_stage(candidate, "sparse")

    def refine(self, candidate: Candidate) -> ActionResult:
        return self._process_stage(candidate, next_refinement(candidate.stage))

    def _process_stage(self, candidate: Candidate, stage: str) -> ActionResult:
        video_id = str(candidate.video_id)
        video = self.videos[video_id]
        frame_ids = self._frame_ids(video_id, stage)
        history = self._history.setdefault(video_id, FrameHistory())
        result = history.process_stage(
            video_id,
            frame_ids,
            self.scorer,
            self.verifier,
            frame_score=self.normalize_score or raw_similarity,
            min_gap=2.0 * max(video.fps, 1.0),
            stage=stage,
            verifier_cost=self.verifier_cost,
        )

        if result.status == ActionStatus.UNRESOLVED:
            remaining = remaining_cost(
                len(video.frame_ids) - len(history.scores), self.verifier_cost, stage
            )
            best = max(history.scores.values())
            if self.normalize_score is None:
                candidate.update(stage, None, remaining, score=best)
            else:
                candidate.update(stage, min(max(best, 1e-5), 1 - 1e-5), remaining)
        else:
            candidate.stage = stage
        return result
