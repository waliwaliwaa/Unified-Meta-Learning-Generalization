from __future__ import annotations

import math


def _check_probability(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


def binary_kl(p: float, q: float) -> float:
    """KL(Bernoulli(p) || Bernoulli(q)) in nats.

    The endpoint conventions are evaluated exactly, so this function is safe
    for empirical risks equal to zero or one.
    """

    p = _check_probability(p, "p")
    q = _check_probability(q, "q")
    if p == q:
        return 0.0
    if q == 0.0:
        return math.inf if p > 0.0 else 0.0
    if q == 1.0:
        return math.inf if p < 1.0 else 0.0
    first = 0.0 if p == 0.0 else p * math.log(p / q)
    second = (
        0.0
        if p == 1.0
        else (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    )
    return first + second


def midpoint_binary_kl(empirical_risk: float, population_risk: float) -> float:
    """Return d(Rhat || (Rhat + R) / 2)."""

    empirical_risk = _check_probability(empirical_risk, "empirical_risk")
    population_risk = _check_probability(population_risk, "population_risk")
    return binary_kl(
        empirical_risk, 0.5 * (empirical_risk + population_risk)
    )


def _invert_midpoint(
    empirical_risk: float,
    divergence_bound: float,
    *,
    upper: bool,
    iterations: int = 100,
) -> float:
    empirical_risk = _check_probability(empirical_risk, "empirical_risk")
    divergence_bound = float(divergence_bound)
    if divergence_bound < 0.0 or not math.isfinite(divergence_bound):
        if math.isinf(divergence_bound) and divergence_bound > 0.0:
            return 1.0 if upper else 0.0
        raise ValueError("divergence_bound must be non-negative and finite")
    endpoint = 1.0 if upper else 0.0
    if divergence_bound == 0.0:
        return empirical_risk
    if midpoint_binary_kl(empirical_risk, endpoint) <= divergence_bound:
        return endpoint

    if upper:
        low, high = empirical_risk, 1.0
        for _ in range(iterations):
            middle = 0.5 * (low + high)
            if (
                midpoint_binary_kl(empirical_risk, middle)
                <= divergence_bound
            ):
                low = middle
            else:
                high = middle
        return low

    low, high = 0.0, empirical_risk
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if midpoint_binary_kl(empirical_risk, middle) <= divergence_bound:
            high = middle
        else:
            low = middle
    return high


def midpoint_kl_risk_interval(
    empirical_risk: float, divergence_bound: float
) -> tuple[float, float]:
    """Invert d(Rhat || (Rhat + R) / 2) <= bound for R."""

    return (
        _invert_midpoint(
            empirical_risk, divergence_bound, upper=False
        ),
        _invert_midpoint(
            empirical_risk, divergence_bound, upper=True
        ),
    )


def midpoint_kl_gap_bound(
    empirical_risk: float, divergence_bound: float
) -> float:
    """Largest absolute risk gap allowed by the midpoint binary-KL bound."""

    lower, upper = midpoint_kl_risk_interval(
        empirical_risk, divergence_bound
    )
    return max(empirical_risk - lower, upper - empirical_risk)
