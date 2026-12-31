"""Progressive detection and at most one Qwen check per refinement."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from bunny.core import (
    ActionResult,
    ActionStatus,
    Candidate,
    ExecutionConfig,
    ReplayOptions,
)
from bunny.operators import FrameScore, FrameScorer, FrameVerifier
from bunny.operators.detection import PreparedYOLOScorer
from bunny.operators.verification import CachedQwenVerifier

from ..config import execution_settings
from .data import FRAME_GROUPS, ObjectQuery, Video

VERIFY_THRESHOLD = 0.25
GROUPS_REACHED = {
    None: 0,
    "sparse": 1,
    "one_third": FRAME_GROUPS // 3,
    "two_thirds": 2 * FRAME_GROUPS // 3,
    "full": FRAME_GROUPS,
}
NEXT_STAGE = {
    None: "one_third",
    "sparse": "one_third",
    "one_third": "two_thirds",
    "two_thirds": "full",
}


def execution_config(settings: dict, k: int | None = None) -> ExecutionConfig:
    return execution_settings(
        settings,
        k=k,
        replay=ReplayOptions(
            initial_batch_charged=False,
            forced_batch_debt=False,
            require_exact_cost=False,
            refine_after_batch=True,
        ),
    )


def evidence_bin(boundaries: Sequence[float], evidence: float) -> int:
    # The first bin is reserved for no detection; the rest are quintiles.
    return 0 if not evidence else 1 + bisect_left(boundaries, evidence)


@dataclass(frozen=True)
class CostModel:
    """Remaining YOLO frames plus expected Qwen calls for this stage and evidence."""

    evidence_boundaries: list[float]
    remaining_calls: dict[str, list[float]]

    def remaining(
        self, unscored: int, stage: str, evidence: float, verifier_cost: float
    ) -> float:
        index = evidence_bin(self.evidence_boundaries, evidence)
        return unscored + verifier_cost * self.remaining_calls[stage][index]


@dataclass
class DetectionHistory:
    """Rejected frames still contribute to the maximum but cannot be checked again."""

    best: float = 0.0
    eligible: dict[int, FrameScore] = field(default_factory=dict)

    def observe(self, frame: int, score: FrameScore) -> None:
        confidence = score.values[0]
        self.best = max(self.best, confidence)
        if confidence >= VERIFY_THRESHOLD:
            self.eligible[frame] = score

    def take_best(self) -> tuple[int, FrameScore]:
        frame = min(self.eligible, key=lambda f: (-self.eligible[f].values[0], f))
        return frame, self.eligible.pop(frame)


@dataclass(kw_only=True)
class YouTube8MProcessor:
    videos: Mapping[str, Video]
    scorer: FrameScorer
    verifier: FrameVerifier
    costs: CostModel | None
    exploration_batch_cost: float
    verifier_cost: float
    _history: dict[str, DetectionHistory] = field(default_factory=dict, init=False)

    def cost_to_explore(self, candidates: Sequence[Candidate]) -> float:
        # Credit uses the calibrated batch price even for the last partial batch.
        return self.exploration_batch_cost

    def explore(self, candidate: Candidate) -> ActionResult:
        return self._advance(candidate, "sparse")

    def refine(self, candidate: Candidate) -> ActionResult:
        return self._advance(candidate, NEXT_STAGE[candidate.stage])

    def _advance(self, candidate: Candidate, stage: str) -> ActionResult:
        video_id = str(candidate.video_id)
        video = self.videos[video_id]
        history = self._history.setdefault(video_id, DetectionHistory())
        start, stop = GROUPS_REACHED[candidate.stage], GROUPS_REACHED[stage]
        frames = [frame for group in video.groups[start:stop] for frame in group]
        scores = self.scorer.score_frames(video_id, frames)
        if set(scores) != set(frames):
            raise ValueError(f"Unexpected detector frames for {video_id}")
        for frame in frames:
            history.observe(frame, scores[frame])

        calls = 0
        accepted = False
        if stage != "sparse" and history.eligible:
            frame, score = history.take_best()
            accepted = self.verifier.verify(video_id, frame, score)
            calls = 1

        if accepted or stage == "full":
            candidate.stage = stage
            status = ActionStatus.ACCEPTED if accepted else ActionStatus.EXHAUSTED
        else:
            status = ActionStatus.UNRESOLVED
            unscored = sum(map(len, video.groups[stop:]))
            # Warm-up ranks by score, so it needs no fitted verifier cost.
            remaining = (
                self.costs.remaining(unscored, stage, history.best, self.verifier_cost)
                if self.costs is not None
                else max(1, unscored)
            )
            # Break priority ties by upstream rank.
            candidate.update(stage, history.best, remaining, score=0.0)

        return ActionResult(
            len(frames) + calls * self.verifier_cost, status, len(frames), calls
        )


def make_processor(
    videos: Mapping[str, Video],
    query: ObjectQuery,
    costs: CostModel | None,
    batch_cost: float,
    verifier_cost: float,
) -> YouTube8MProcessor:
    return YouTube8MProcessor(
        videos=videos,
        costs=costs,
        scorer=PreparedYOLOScorer(query.detections),
        verifier=CachedQwenVerifier(query.judgments),
        exploration_batch_cost=batch_cost,
        verifier_cost=verifier_cost,
    )
