"""Deterministic executor shared by the four evaluation policies."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .core import (
    ActionResult,
    ActionStatus,
    Candidate,
    ExecutionConfig,
    ExecutionResult,
    InitialEstimate,
    Policy,
    Step,
    VideoProcessor,
)

InitialEstimator = Callable[[Hashable, int], InitialEstimate]
ActionObserver = Callable[[Candidate, ActionResult], None]


class ProbabilityModel(Protocol):
    def probability(self, evidence: float, stage: str) -> float: ...


def execute(
    video_ids: Sequence[Hashable],
    processor: VideoProcessor,
    *,
    policy: Policy,
    config: ExecutionConfig | None = None,
    model: ProbabilityModel | None = None,
    initial_estimate: InitialEstimator | None = None,
    observe_action: ActionObserver | None = None,
) -> ExecutionResult:
    """Run one LIMIT query with a fresh processor.

    An action observer may read the candidate after scoring or verification.
    It must not change the candidate or retain it as an observation snapshot.
    """
    policy = Policy(policy)
    if policy in (Policy.BUNNY, Policy.BUNNY_R) and model is None:
        raise ValueError(f"{policy.value} requires an eventual-success model")
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("upstream order contains duplicate video IDs")

    run = _Execution(
        candidates=[Candidate(video_id) for video_id in video_ids],
        processor=processor,
        config=config or ExecutionConfig(),
        policy=policy,
        model=model,
        observe_action=observe_action,
    )
    if policy == Policy.ORDERED_SCAN:
        run.ordered_scan()
    elif policy == Policy.BUNNY_R:
        if initial_estimate is None:
            raise ValueError("bunny_r requires an initial estimate")
        run.refinement_only(initial_estimate)
    else:
        run.progressive()
    return run.result()


@dataclass
class _Execution:
    """One query's state. Ranks are one-based positions in the upstream order."""

    candidates: list[Candidate]
    processor: VideoProcessor
    config: ExecutionConfig
    policy: Policy
    model: ProbabilityModel | None
    observe_action: ActionObserver | None

    accepted: list[Hashable] = field(default_factory=list)
    queue: list[tuple[float, float, int]] = field(default_factory=list)
    credit: float = 0.0
    videos_explored: int = 0

    exploration_cost: float = 0.0
    refinement_cost: float = 0.0
    scored_frames: int = 0
    verifier_calls: int = 0
    refined_ranks: set[int] = field(default_factory=set)
    trace: list[Step] = field(default_factory=list)

    def progressive(self) -> None:
        """Algorithm 1: Bunny and its exploration-only variant, Bunny-E."""
        while len(self.accepted) < self.config.k:
            # Explore new candidates in upstream order.
            if self.videos_explored < len(self.candidates):
                start = self.videos_explored
                batch = self.candidates[start : start + self.config.cohort_size]
                cost = self.processor.cost_to_explore(batch)
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError("exploration cost must be finite and nonnegative")
                # The experiments require credit for the entire batch unless Q is empty.
                if not self.queue or self.credit + 1e-9 >= cost:
                    self.explore_batch(batch, cost)
                    if not self.config.replay.refine_after_batch or not self.queue:
                        continue

            # Refine the highest-priority candidate, if any remain.
            if not self.queue:
                break
            self.refine_one_stage(self.pop_max())

    def explore_batch(
        self, batch: list[Candidate], estimated_cost: float | None = None
    ) -> bool:
        """Score sparse frames and enqueue unresolved videos. Ordered Scan uses one video."""
        forced = not self.queue
        prepare = getattr(self.processor, "prepare_exploration", None)
        if prepare is not None and self.policy != Policy.ORDERED_SCAN:
            prepare(batch)

        cost = 0.0
        unresolved = False
        first_rank = self.videos_explored + 1
        ranks = range(first_rank, first_rank + len(batch))
        for rank, candidate in zip(ranks, batch, strict=True):
            result = self.processor.explore(candidate)
            if result.status == ActionStatus.ACCEPTED or result.verifier_calls:
                raise ValueError("sparse exploration must not verify or accept a video")
            if self.observe_action is not None:
                self.observe_action(candidate, result)
            cost += result.cost
            self.scored_frames += result.scored_frames
            if result.status == ActionStatus.UNRESOLVED:
                if candidate.stage is None:
                    raise ValueError("unresolved exploration must set candidate stage")
                unresolved = True
                if self.policy != Policy.ORDERED_SCAN:
                    self.enqueue(rank)

        if estimated_cost is not None:
            replay = self.config.replay
            if replay.require_exact_cost and not math.isclose(
                cost, estimated_cost, rel_tol=1e-12, abs_tol=1e-9
            ):
                raise ValueError("estimated exploration cost differs from actual cost")
            if self.videos_explored or replay.initial_batch_charged:
                self.credit -= estimated_cost
                if forced and not replay.forced_batch_debt:
                    self.credit = max(0.0, self.credit)
        self.exploration_cost += cost
        self.videos_explored += len(batch)
        self.trace.append(
            Step(
                len(self.trace) + 1,
                "explore",
                tuple(ranks),
                cost,
                self.credit,
                stage="sparse",
            )
        )
        return unresolved

    def refine_one_stage(self, rank: int) -> bool:
        """Accept a match, reprioritize an unresolved video, or discard an exhausted one."""
        candidate = self.candidates[rank - 1]
        previous_stage = candidate.stage
        result = self.processor.refine(candidate)
        if candidate.stage is None or candidate.stage == previous_stage:
            raise ValueError("refinement must advance candidate stage")
        if self.observe_action is not None:
            self.observe_action(candidate, result)

        self.refinement_cost += result.cost
        if self.policy in (Policy.BUNNY, Policy.BUNNY_E):
            self.credit += result.cost / self.config.tau
        if result.status == ActionStatus.ACCEPTED:
            self.accepted.append(candidate.video_id)
        elif (
            result.status == ActionStatus.UNRESOLVED
            and self.policy != Policy.ORDERED_SCAN
        ):
            self.enqueue(rank)

        self.refined_ranks.add(rank)
        self.scored_frames += result.scored_frames
        self.verifier_calls += result.verifier_calls
        self.trace.append(
            Step(
                len(self.trace) + 1,
                "refine",
                (rank,),
                result.cost,
                self.credit,
                accepted=result.status == ActionStatus.ACCEPTED,
                stage=candidate.stage,
            )
        )
        return result.status == ActionStatus.UNRESOLVED

    def enqueue(self, rank: int) -> None:
        candidate = self.candidates[rank - 1]
        evidence = candidate.evidence
        score = candidate.score if candidate.score is not None else evidence
        if candidate.stage is None or score is None or candidate.remaining_cost is None:
            raise ValueError(
                "unresolved candidate needs a stage, score and remaining cost"
            )
        if self.policy == Policy.BUNNY_E:
            priority = evidence if evidence is not None else score
        else:
            if evidence is None:
                raise ValueError("model-based priority requires normalized evidence")
            assert self.model is not None
            probability = self.model.probability(evidence, candidate.stage)
            if not 0 <= probability <= 1:
                raise ValueError(
                    "eventual-success model returned an invalid probability"
                )
            priority = probability / candidate.remaining_cost

        # heapq pops the smallest key: prefer higher priority, higher score, then earlier rank.
        heapq.heappush(self.queue, (-priority, -score, rank))

    def pop_max(self) -> int:
        _, _, rank = heapq.heappop(self.queue)
        return rank

    def ordered_scan(self) -> None:
        for rank, candidate in enumerate(self.candidates, 1):
            if len(self.accepted) >= self.config.k:
                break
            unresolved = self.explore_batch([candidate])
            while unresolved:
                unresolved = self.refine_one_stage(rank)

    def refinement_only(self, initial_estimate: InitialEstimator) -> None:
        """Compare the next unopened video with the best partially processed one."""
        next_rank = 1
        while len(self.accepted) < self.config.k:
            if next_rank <= len(self.candidates):
                video_id = self.candidates[next_rank - 1].video_id
                estimate = initial_estimate(video_id, next_rank)
                priority = estimate.probability / estimate.remaining_cost
                # Continue refining the current pool on ties.
                if not self.queue or priority > -self.queue[0][0]:
                    self.refine_one_stage(next_rank)
                    next_rank += 1
                    continue
            if not self.queue:
                break
            self.refine_one_stage(self.pop_max())

    def result(self) -> ExecutionResult:
        return ExecutionResult(
            policy=self.policy,
            requested_k=self.config.k,
            video_ids=tuple(self.accepted),
            exploration_cost=self.exploration_cost,
            refinement_cost=self.refinement_cost,
            scored_frames=self.scored_frames,
            verifier_calls=self.verifier_calls,
            videos_explored=self.videos_explored,
            videos_refined=len(self.refined_ranks),
            trace=tuple(self.trace),
        )
