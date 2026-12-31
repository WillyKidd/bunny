"""Frame work shared by the Charades and V3C1 CLIP experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from bunny.core import ActionResult, ActionStatus
from bunny.operators import FrameScore, FrameScorer, FrameVerifier

REFINEMENTS = ("one_third", "two_thirds", "full")
TOP_FRAMES = 6
MAX_VERIFICATIONS = 2


def next_refinement(stage: str | None) -> str:
    # Bunny-R starts without a sparse stage.
    if stage in (None, "sparse"):
        return REFINEMENTS[0]
    if stage == REFINEMENTS[-1]:
        raise ValueError("cannot refine past full coverage")
    return REFINEMENTS[REFINEMENTS.index(stage) + 1]


def remaining_cost(
    unscored: int, verifier_cost: float, stage: str | None = None
) -> float:
    """Budget each unseen frame once and up to two calls per remaining refinement."""
    completed = 0 if stage in (None, "sparse") else REFINEMENTS.index(stage) + 1
    return unscored + (len(REFINEMENTS) - completed) * MAX_VERIFICATIONS * verifier_cost


@dataclass
class FrameHistory:
    """One video's cumulative scores and verifier calls, keyed by frame ID."""

    scores: dict[int, float] = field(default_factory=dict)
    verified: set[int] = field(default_factory=set)

    def top_frames(self, min_gap: float) -> list[int]:
        """Rank all scored frames, breaking ties by the earlier frame."""
        selected: list[int] = []
        for frame in sorted(self.scores, key=lambda f: (-self.scores[f], f)):
            if all(abs(frame - earlier) >= min_gap for earlier in selected):
                selected.append(frame)
                if len(selected) == TOP_FRAMES:
                    break
        return selected

    def process_stage(
        self,
        video_id: str,
        frame_ids: Sequence[int],
        scorer: FrameScorer,
        verifier: FrameVerifier,
        *,
        frame_score: Callable[[FrameScore], float],
        min_gap: float,
        stage: str,
        verifier_cost: float,
    ) -> ActionResult:
        """Score unseen frames, then verify only during refinement."""
        new = [frame for frame in frame_ids if frame not in self.scores]
        scored_frames = len(new)
        if new:
            observed = scorer.score_frames(video_id, new)
            if set(observed) != set(new):
                raise ValueError(f"scorer returned the wrong frames for {video_id}")
            self.scores.update({frame: frame_score(observed[frame]) for frame in new})
        if stage == "sparse":
            return ActionResult(scored_frames, ActionStatus.UNRESOLVED, scored_frames)

        calls = 0
        status = ActionStatus.EXHAUSTED if stage == "full" else ActionStatus.UNRESOLVED
        # Previously rejected frames still count toward the spaced top six.
        for frame in self.top_frames(min_gap):
            if frame in self.verified:
                continue
            accepted = verifier.verify(
                video_id, frame, FrameScore((self.scores[frame],))
            )
            self.verified.add(frame)
            calls += 1
            if accepted:
                status = ActionStatus.ACCEPTED
                break
            if calls == MAX_VERIFICATIONS:
                break
        return ActionResult(
            scored_frames + calls * verifier_cost,
            status,
            scored_frames=scored_frames,
            verifier_calls=calls,
        )
