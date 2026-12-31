"""Shared vocabulary for staged video processing and execution."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol


def _check_count(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


class Policy(str, Enum):
    ORDERED_SCAN = "ordered_scan"
    BUNNY_E = "bunny_e"
    BUNNY_R = "bunny_r"
    BUNNY = "bunny"


class ActionStatus(str, Enum):
    UNRESOLVED = "unresolved"
    ACCEPTED = "accepted"
    EXHAUSTED = "exhausted"


@dataclass
class Candidate:
    """An unprocessed video starts with just its ID.

    Unresolved videos carry evidence for the probability model. The optional
    score breaks ties, or ranks videos directly during raw-score warm-up.
    """

    video_id: Hashable
    stage: str | None = field(default=None, init=False)
    evidence: float | None = field(default=None, init=False)
    remaining_cost: float | None = field(default=None, init=False)
    score: float | None = field(default=None, init=False)

    def update(
        self,
        stage: str,
        evidence: float | None,
        remaining_cost: float,
        score: float | None = None,
    ) -> None:
        if not stage:
            raise ValueError("stage must be nonempty")
        if evidence is not None and (
            not math.isfinite(evidence) or not 0 <= evidence <= 1
        ):
            raise ValueError("evidence must be in [0, 1]")
        if not math.isfinite(remaining_cost) or remaining_cost <= 0:
            raise ValueError("remaining_cost must be positive and finite")
        if score is not None and not math.isfinite(score):
            raise ValueError("score must be finite")
        if evidence is None and score is None:
            raise ValueError("unresolved candidate needs evidence or a raw score")
        self.stage = stage
        self.evidence = evidence
        self.remaining_cost = remaining_cost
        self.score = score


@dataclass(frozen=True)
class ActionResult:
    """The cost and outcome of one exploration or refinement action."""

    cost: float
    status: ActionStatus
    scored_frames: int = 0
    verifier_calls: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.status, ActionStatus):
            raise TypeError("status must be an ActionStatus")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError("cost must be finite and nonnegative")
        _check_count("scored_frames", self.scored_frames)
        _check_count("verifier_calls", self.verifier_calls)


class VideoProcessor(Protocol):
    """Process stages for one query and one policy execution.

    The executor decides which video goes next. Each action advances its
    candidate's stage; an unresolved action also updates its evidence.
    An optional ``prepare_exploration(batch)`` may batch scoring, but cannot
    change the work charged for that batch.
    """

    def cost_to_explore(self, candidates: Sequence[Candidate]) -> float: ...

    def explore(self, candidate: Candidate) -> ActionResult: ...

    def refine(self, candidate: Candidate) -> ActionResult: ...


@dataclass(frozen=True, kw_only=True)
class InitialEstimate:
    """Bunny-R's estimate before it processes a video."""

    probability: float
    remaining_cost: float

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("probability must be in [0, 1]")
        if not math.isfinite(self.remaining_cost) or self.remaining_cost <= 0:
            raise ValueError("remaining_cost must be positive and finite")


@dataclass(frozen=True, kw_only=True)
class ReplayOptions:
    """Exploration credit rules for replaying the original experiments.

    Charades uses the defaults. V3C1 does not charge credit for the first
    batch. YouTube-8M also floors credit at zero after forced exploration,
    uses a calibrated batch price, and refines once after opening a batch.
    Reported cost always counts actual work, even when credit uses a different price.
    """

    initial_batch_charged: bool = True
    forced_batch_debt: bool = True
    require_exact_cost: bool = True  # Otherwise the batch price is an estimate.
    refine_after_batch: bool = False


@dataclass(frozen=True)
class ExecutionConfig:
    k: int = 20
    cohort_size: int = 20
    tau: float = 4.0
    replay: ReplayOptions = field(default_factory=ReplayOptions)

    def __post_init__(self) -> None:
        _check_count("k", self.k)
        _check_count("cohort_size", self.cohort_size)
        if self.k <= 0 or self.cohort_size <= 0:
            raise ValueError("k and cohort_size must be positive")
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be positive and finite")


@dataclass(frozen=True)
class Step:
    sequence: int
    action: Literal["explore", "refine"]
    ranks: tuple[int, ...]
    cost: float
    credit_after: float
    accepted: bool = False
    stage: str | None = None

    def __post_init__(self) -> None:
        if self.action not in ("explore", "refine"):
            raise ValueError("unknown execution action")


@dataclass(frozen=True)
class ExecutionResult:
    policy: Policy
    requested_k: int
    video_ids: tuple[Hashable, ...]
    exploration_cost: float
    refinement_cost: float
    scored_frames: int
    verifier_calls: int
    videos_explored: int
    videos_refined: int
    trace: tuple[Step, ...]

    @property
    def total_cost(self) -> float:
        return self.exploration_cost + self.refinement_cost

    @property
    def reached_k(self) -> bool:
        return len(self.video_ids) >= self.requested_k
