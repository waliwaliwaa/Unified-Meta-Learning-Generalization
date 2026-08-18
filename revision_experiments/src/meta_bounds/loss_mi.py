from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from .binary_kl import midpoint_kl_risk_interval


@dataclass(frozen=True)
class DiscreteMutualInformation:
    value_nats: float
    empirical_value_nats: float
    bias_correction_nats: float
    n_samples: int
    x_cardinality: int
    y_cardinality: int
    joint_cardinality: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LossBoundEstimate:
    empirical_risk: float
    population_risk: float
    signed_gap: float
    observed_gap: float
    square_bound: float
    binary_kl_upper_gap: float
    weighted_bound: float
    variance_bound: float
    weighted_c1: float
    weighted_c2: float
    variance_c1: float
    variance_c2: float
    gamma: float
    gamma_variance: float
    full_loss_mi: DiscreteMutualInformation
    paired_loss_mi: DiscreteMutualInformation
    single_loss_mi: DiscreteMutualInformation
    fast_rate_information_nats: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["full_loss_mi"] = self.full_loss_mi.to_dict()
        payload["paired_loss_mi"] = self.paired_loss_mi.to_dict()
        payload["single_loss_mi"] = self.single_loss_mi.to_dict()
        return payload


def _as_one_dimensional_int(values: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if result.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.issubdtype(result.dtype, np.integer):
        if not np.all(np.equal(result, np.round(result))):
            raise ValueError(f"{name} must contain integer-valued categories")
        result = np.round(result).astype(np.int64)
    else:
        result = result.astype(np.int64, copy=False)
    return result


def discrete_mutual_information(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bias_correct: bool = True,
) -> DiscreteMutualInformation:
    """Estimate discrete mutual information with a support-aware bias correction.

    The correction subtracts the first-order plug-in bias
    ``(K_xy - K_x - K_y + 1) / (2N)`` when it is positive. This is the
    entropy-bias expansion evaluated on the observed support. It is useful for
    the sparse 4-bit loss vectors in the meta-supersample experiment and keeps
    independence controls close to zero without changing perfect-channel
    limits materially at large sample sizes.
    """

    x = _as_one_dimensional_int(x, "x")
    y = _as_one_dimensional_int(y, "y")
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")

    _, x_inverse = np.unique(x, return_inverse=True)
    _, y_inverse = np.unique(y, return_inverse=True)
    x_cardinality = int(x_inverse.max()) + 1
    y_cardinality = int(y_inverse.max()) + 1
    counts = np.zeros((x_cardinality, y_cardinality), dtype=np.int64)
    np.add.at(counts, (x_inverse, y_inverse), 1)

    n_samples = int(x.size)
    probabilities = counts.astype(np.float64) / n_samples
    px = probabilities.sum(axis=1, keepdims=True)
    py = probabilities.sum(axis=0, keepdims=True)
    nonzero = counts > 0
    empirical = float(
        np.sum(
            probabilities[nonzero]
            * np.log(
                probabilities[nonzero]
                / (px @ py)[nonzero]
            )
        )
    )
    joint_cardinality = int(np.count_nonzero(nonzero))
    correction = max(
        (
            joint_cardinality
            - x_cardinality
            - y_cardinality
            + 1
        )
        / (2.0 * n_samples),
        0.0,
    )
    value = max(empirical - correction, 0.0) if bias_correct else empirical
    return DiscreteMutualInformation(
        value_nats=float(value),
        empirical_value_nats=empirical,
        bias_correction_nats=float(correction if bias_correct else 0.0),
        n_samples=n_samples,
        x_cardinality=x_cardinality,
        y_cardinality=y_cardinality,
        joint_cardinality=joint_cardinality,
    )


def _validate_binary(values: np.ndarray, name: str) -> np.ndarray:
    result = _as_one_dimensional_int(values, name)
    if not np.all((result == 0) | (result == 1)):
        raise ValueError(f"{name} must contain only zero and one")
    return result


def _c1_weighted(c2: float) -> float:
    if c2 < 1e-5:
        # Series of -log(2-exp(2c))/(2c)-1 around c=0.
        return max(2.0 * c2 + 4.0 * c2 * c2, 0.0)
    delta = math.expm1(2.0 * c2)
    value = -math.log1p(-delta) / (2.0 * c2) - 1.0
    return max(value, 0.0)


def _optimize_fast_rate(
    base_quantity: float,
    information_nats: float,
    *,
    gamma: float | None,
) -> tuple[float, float, float]:
    upper = math.log(2.0) / 2.0
    epsilon = 1e-9

    def objective(c2: float) -> float:
        base_c1 = _c1_weighted(c2)
        c1 = base_c1 if gamma is None else base_c1 / (gamma**2)
        return c1 * base_quantity + information_nats / c2

    # Deterministic golden-section minimization keeps the isolated experiment
    # environment free of a SciPy dependency.
    left = epsilon
    right = upper - epsilon
    inverse_phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - inverse_phi * (right - left)
    x2 = left + inverse_phi * (right - left)
    f1 = objective(x1)
    f2 = objective(x2)
    for _ in range(200):
        if f1 <= f2:
            right = x2
            x2 = x1
            f2 = f1
            x1 = right - inverse_phi * (right - left)
            f1 = objective(x1)
        else:
            left = x1
            x1 = x2
            f1 = f2
            x2 = left + inverse_phi * (right - left)
            f2 = objective(x2)
    c2 = 0.5 * (left + right)
    optimum = objective(c2)
    if not math.isfinite(optimum):
        raise RuntimeError("fast-rate optimization produced a non-finite value")
    base_c1 = _c1_weighted(c2)
    c1 = base_c1 if gamma is None else base_c1 / (gamma**2)
    return float(optimum), float(c1), c2


def estimate_loss_bounds(
    *,
    loss_00: np.ndarray,
    loss_11: np.ndarray,
    loss_10: np.ndarray,
    loss_01: np.ndarray,
    task_membership: np.ndarray,
    sample_membership: np.ndarray,
    run_ids: np.ndarray,
    gamma: float = 0.9,
    bias_correct_mi: bool = True,
) -> LossBoundEstimate:
    """Estimate the Figure-4 loss bounds from binary meta-supersample losses.

    Losses follow the paper's order
    ``L_j^i = (L_00, L_11, L_10, L_01)``. The pooled estimator treats
    task/sample coordinates as exchangeable draws from the unconditional
    meta-supersample distribution. ``run_ids`` are used only for the
    run-level risk-square term in the gamma-variance estimate.
    """

    loss_00 = _validate_binary(loss_00, "loss_00")
    loss_11 = _validate_binary(loss_11, "loss_11")
    loss_10 = _validate_binary(loss_10, "loss_10")
    loss_01 = _validate_binary(loss_01, "loss_01")
    task_membership = _validate_binary(task_membership, "task_membership")
    sample_membership = _validate_binary(
        sample_membership, "sample_membership"
    )
    run_ids = _as_one_dimensional_int(run_ids, "run_ids")
    arrays = (
        loss_00,
        loss_11,
        loss_10,
        loss_01,
        task_membership,
        sample_membership,
        run_ids,
    )
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("all inputs must have the same shape")
    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma must lie strictly between zero and one")

    selector = 2 * task_membership + sample_membership
    full_loss_code = (
        loss_00
        + 2 * loss_11
        + 4 * loss_10
        + 8 * loss_01
    )
    full_loss_mi = discrete_mutual_information(
        full_loss_code, selector, bias_correct=bias_correct_mi
    )

    psi = np.bitwise_xor(task_membership, sample_membership)
    task_for_fast_pair = 1 - psi
    plus = np.where(task_for_fast_pair == 0, loss_01, loss_11)
    minus = np.where(task_for_fast_pair == 0, loss_00, loss_10)
    pair_code = 2 * plus + minus
    paired_loss_mi = discrete_mutual_information(
        pair_code, sample_membership, bias_correct=bias_correct_mi
    )
    single_loss_mi = discrete_mutual_information(
        plus, sample_membership, bias_correct=bias_correct_mi
    )
    fast_information = min(
        paired_loss_mi.value_nats,
        2.0 * single_loss_mi.value_nats,
    )

    selected_task_zero = np.where(
        sample_membership == 0, loss_00, loss_01
    )
    selected_task_one = np.where(
        sample_membership == 0, loss_10, loss_11
    )
    empirical_losses = np.where(
        task_membership == 0, selected_task_zero, selected_task_one
    )

    complement_sample = 1 - sample_membership
    complement_task_zero = np.where(
        complement_sample == 0, loss_00, loss_01
    )
    complement_task_one = np.where(
        complement_sample == 0, loss_10, loss_11
    )
    population_losses = np.where(
        task_membership == 0, complement_task_one, complement_task_zero
    )

    empirical_risk = float(np.mean(empirical_losses))
    population_risk = float(np.mean(population_losses))
    signed_gap = population_risk - empirical_risk
    observed_gap = abs(signed_gap)

    run_risks = [
        float(np.mean(empirical_losses[run_ids == run_id]))
        for run_id in np.unique(run_ids)
    ]
    empirical_risk_square = float(np.mean(np.square(run_risks)))
    gamma_variance = max(
        empirical_risk
        - (1.0 - gamma**2) * empirical_risk_square,
        0.0,
    )

    square_bound = math.sqrt(2.0 * full_loss_mi.value_nats)
    _, upper_risk = midpoint_kl_risk_interval(
        empirical_risk, full_loss_mi.value_nats
    )
    binary_kl_upper_gap = max(upper_risk - empirical_risk, 0.0)
    weighted_bound, weighted_c1, weighted_c2 = _optimize_fast_rate(
        empirical_risk, fast_information, gamma=None
    )
    variance_bound, variance_c1, variance_c2 = _optimize_fast_rate(
        gamma_variance, fast_information, gamma=gamma
    )

    return LossBoundEstimate(
        empirical_risk=empirical_risk,
        population_risk=population_risk,
        signed_gap=signed_gap,
        observed_gap=observed_gap,
        square_bound=square_bound,
        binary_kl_upper_gap=binary_kl_upper_gap,
        weighted_bound=weighted_bound,
        variance_bound=variance_bound,
        weighted_c1=weighted_c1,
        weighted_c2=weighted_c2,
        variance_c1=variance_c1,
        variance_c2=variance_c2,
        gamma=float(gamma),
        gamma_variance=gamma_variance,
        full_loss_mi=full_loss_mi,
        paired_loss_mi=paired_loss_mi,
        single_loss_mi=single_loss_mi,
        fast_rate_information_nats=float(fast_information),
    )
