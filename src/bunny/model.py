"""Stage-aware eventual-success model used for candidate prioritization."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


def _logit(value: float, epsilon: float) -> float:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("evidence must be in [0, 1]")
    clipped = min(max(value, epsilon), 1 - epsilon)
    return math.log(clipped / (1 - clipped))


@dataclass(frozen=True)
class EventualSuccessModel:
    """logit(p) = alpha + beta*logit(evidence) + gamma[failed stage]."""

    alpha: float
    beta: float
    gamma: dict[str, float]
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if not 0 < self.epsilon < 0.5 or not math.isfinite(self.epsilon):
            raise ValueError("epsilon must be finite and in (0, 0.5)")
        if not all(
            math.isfinite(x) for x in (self.alpha, self.beta, *self.gamma.values())
        ):
            raise ValueError("model coefficients must be finite")

    def probability(self, evidence: float, stage: str) -> float:
        if stage != "sparse" and stage not in self.gamma:
            raise ValueError(f"no failure adjustment for stage {stage!r}")
        linear = self.alpha + self.beta * _logit(evidence, self.epsilon)
        linear += 0.0 if stage == "sparse" else self.gamma[stage]
        return 1 / (1 + math.exp(-min(max(linear, -35), 35)))


@dataclass(frozen=True)
class CalibrationExample:
    evidence: float
    stage: str
    eventual_hit: bool
    inclusion_probability: float = 1.0


def fit_eventual_success(
    examples: Iterable[CalibrationExample],
    *,
    failed_stages: tuple[str, ...] = ("one_third", "two_thirds"),
    regularization_c: float = 1.0,
    epsilon: float = 1e-6,
) -> EventualSuccessModel:
    """Fit the replay's weighted L2-logistic calibration model.

    NumPy and scikit-learn are needed only for calibration, not execution.
    Each row represents an unresolved video at a stage, labeled by whether
    it is eventually accepted when processing continues.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rows = list(examples)
    if not rows or len({row.eventual_hit for row in rows}) != 2:
        raise ValueError("calibration needs both accepted and rejected examples")
    if "sparse" in failed_stages or len(set(failed_stages)) != len(failed_stages):
        raise ValueError("failed_stages must be distinct and exclude sparse")
    design = []
    weights = []
    for row in rows:
        if row.stage != "sparse" and row.stage not in failed_stages:
            raise ValueError(f"unsupported stage: {row.stage}")
        if not 0 < row.inclusion_probability <= 1:
            raise ValueError("inclusion_probability must be in (0, 1]")
        design.append(
            [_logit(row.evidence, epsilon)]
            + [float(row.stage == stage) for stage in failed_stages]
        )
        weights.append(1 / row.inclusion_probability)
    weights_array = np.asarray(weights, dtype=float)
    weights_array /= weights_array.mean()
    fitted = LogisticRegression(C=regularization_c, max_iter=1000, solver="lbfgs")
    fitted.fit(
        np.asarray(design),
        [row.eventual_hit for row in rows],
        sample_weight=weights_array,
    )
    return EventualSuccessModel(
        alpha=float(fitted.intercept_[0]),
        beta=float(fitted.coef_[0, 0]),
        gamma={
            stage: float(fitted.coef_[0, i + 1])
            for i, stage in enumerate(failed_stages)
        },
        epsilon=epsilon,
    )
