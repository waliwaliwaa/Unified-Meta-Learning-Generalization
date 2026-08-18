from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch

from .covariance import CovarianceLogDet, covariance_logdet


@dataclass(frozen=True)
class StepEstimate:
    step: int
    step_weight: int
    inner: CovarianceLogDet
    outer: CovarianceLogDet
    covariance_bound: float
    trace_relaxation: float
    gradient_second_moment_proxy: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["inner"] = self.inner.to_dict()
        payload["outer"] = self.outer.to_dict()
        return payload


class AlternatingBoundTracker:
    """Accumulate plug-in estimates for the separate train/test bound.

    Theorem 19 has the form

    ``sqrt(sum_t(inner_logdet_t + outer_logdet_t) / (n * m_query))``.

    Measurements can be taken every few training steps. ``step_weight`` records
    the number of trajectory steps represented by the current Monte Carlo
    estimate.
    """

    def __init__(self, *, n_tasks: int, m_query: int) -> None:
        if n_tasks <= 0 or m_query <= 0:
            raise ValueError("n_tasks and m_query must be positive")
        self.n_tasks = int(n_tasks)
        self.m_query = int(m_query)
        self._logdet_sum = 0.0
        self._trace_sum = 0.0
        self._second_moment_sum = 0.0
        self.history: list[StepEstimate] = []

    @property
    def denominator(self) -> int:
        return self.n_tasks * self.m_query

    def add(
        self,
        *,
        step: int,
        inner_samples: torch.Tensor,
        outer_samples: torch.Tensor,
        inner_coefficient: float,
        outer_coefficient: float,
        step_weight: int = 1,
    ) -> StepEstimate:
        if step_weight <= 0:
            raise ValueError("step_weight must be positive")

        inner = covariance_logdet(inner_samples, inner_coefficient)
        outer = covariance_logdet(outer_samples, outer_coefficient)
        weight = int(step_weight)

        self._logdet_sum += weight * (inner.logdet + outer.logdet)
        self._trace_sum += weight * (
            inner.coefficient * inner.covariance_trace
            + outer.coefficient * outer.covariance_trace
        )
        self._second_moment_sum += weight * (
            inner.coefficient * inner.second_moment
            + outer.coefficient * outer.second_moment
        )

        estimate = StepEstimate(
            step=int(step),
            step_weight=weight,
            inner=inner,
            outer=outer,
            covariance_bound=math.sqrt(max(self._logdet_sum, 0.0) / self.denominator),
            trace_relaxation=math.sqrt(max(self._trace_sum, 0.0) / self.denominator),
            gradient_second_moment_proxy=math.sqrt(
                max(self._second_moment_sum, 0.0) / self.denominator
            ),
        )
        self.history.append(estimate)
        return estimate


@dataclass(frozen=True)
class MultiStepEstimate:
    step: int
    step_weight: int
    inner: tuple[CovarianceLogDet, ...]
    outer: CovarianceLogDet
    covariance_bound: float
    trace_relaxation: float
    gradient_second_moment_proxy: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["inner"] = [value.to_dict() for value in self.inner]
        payload["outer"] = self.outer.to_dict()
        return payload


class MultiStepAlternatingBoundTracker:
    """Accumulate a separate information term for every inner SGLD step."""

    def __init__(self, *, n_tasks: int, m_query: int) -> None:
        if n_tasks <= 0 or m_query <= 0:
            raise ValueError("n_tasks and m_query must be positive")
        self.n_tasks = int(n_tasks)
        self.m_query = int(m_query)
        self._logdet_sum = 0.0
        self._trace_sum = 0.0
        self._second_moment_sum = 0.0
        self.history: list[MultiStepEstimate] = []

    @property
    def denominator(self) -> int:
        return self.n_tasks * self.m_query

    def add(
        self,
        *,
        step: int,
        inner_samples: list[torch.Tensor] | tuple[torch.Tensor, ...],
        outer_samples: torch.Tensor,
        inner_coefficient: float,
        outer_coefficient: float,
        step_weight: int = 1,
    ) -> MultiStepEstimate:
        if not inner_samples:
            raise ValueError("at least one inner transition is required")
        if step_weight <= 0:
            raise ValueError("step_weight must be positive")

        inner = tuple(
            covariance_logdet(samples, inner_coefficient)
            for samples in inner_samples
        )
        outer = covariance_logdet(outer_samples, outer_coefficient)
        weight = int(step_weight)
        self._logdet_sum += weight * (
            sum(value.logdet for value in inner) + outer.logdet
        )
        self._trace_sum += weight * (
            sum(value.coefficient * value.covariance_trace for value in inner)
            + outer.coefficient * outer.covariance_trace
        )
        self._second_moment_sum += weight * (
            sum(value.coefficient * value.second_moment for value in inner)
            + outer.coefficient * outer.second_moment
        )
        estimate = MultiStepEstimate(
            step=int(step),
            step_weight=weight,
            inner=inner,
            outer=outer,
            covariance_bound=math.sqrt(
                max(self._logdet_sum, 0.0) / self.denominator
            ),
            trace_relaxation=math.sqrt(
                max(self._trace_sum, 0.0) / self.denominator
            ),
            gradient_second_moment_proxy=math.sqrt(
                max(self._second_moment_sum, 0.0) / self.denominator
            ),
        )
        self.history.append(estimate)
        return estimate
