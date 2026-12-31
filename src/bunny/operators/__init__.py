"""Small query-bound contracts for frame scoring and verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class FrameScore:
    """Raw scorer output; a detector may also identify a proposal to verify."""

    values: tuple[float, ...]
    proposal_box: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if not self.values or not all(math.isfinite(value) for value in self.values):
            raise ValueError("frame scores must be nonempty and finite")


class FrameScorer(Protocol):
    """Score only the requested frames for one query."""

    def score_frames(
        self, video_id: str, frame_ids: Sequence[int]
    ) -> Mapping[int, FrameScore]: ...


class FrameVerifier(Protocol):
    """Check one selected frame; the workload decides when to invoke this."""

    def verify(self, video_id: str, frame_id: int, score: FrameScore) -> bool: ...
