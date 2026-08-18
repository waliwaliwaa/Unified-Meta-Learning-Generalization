from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch


@dataclass(frozen=True)
class CovarianceLogDet:
    """Monte Carlo statistics for ``Cov[g]``.

    ``logdet`` is ``log det(I + coefficient * covariance)``. The estimator is
    computed in sample space, not parameter space.
    """

    n_samples: int
    dimension: int
    empirical_rank: int
    coefficient: float
    covariance_trace: float
    second_moment: float
    logdet: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_samples(samples: torch.Tensor) -> torch.Tensor:
    if not isinstance(samples, torch.Tensor):
        samples = torch.as_tensor(samples)
    if samples.ndim != 2:
        raise ValueError(
            f"gradient samples must have shape [n_samples, dimension], got {tuple(samples.shape)}"
        )
    if samples.shape[0] < 1 or samples.shape[1] < 1:
        raise ValueError("gradient samples must be non-empty")
    samples = samples.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(samples).all():
        raise ValueError("gradient samples contain NaN or infinity")
    return samples


def covariance_logdet(
    samples: torch.Tensor,
    coefficient: float,
    *,
    unbiased: bool = True,
) -> CovarianceLogDet:
    """Estimate ``log det(I + coefficient * Cov[g])``.

    For centered samples ``X`` and covariance ``X.T @ X / q``, the non-zero
    eigenvalues equal those of ``X @ X.T / q``. This avoids allocating a
    parameter-dimension square matrix.
    """

    x = _validate_samples(samples)
    coefficient = float(coefficient)
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("coefficient must be finite and non-negative")

    n_samples, dimension = x.shape
    second_moment = torch.mean(torch.sum(x * x, dim=1)).item()
    if n_samples == 1 or coefficient == 0:
        return CovarianceLogDet(
            n_samples=n_samples,
            dimension=dimension,
            empirical_rank=0,
            coefficient=coefficient,
            covariance_trace=0.0,
            second_moment=second_moment,
            logdet=0.0,
        )

    centered = x - x.mean(dim=0, keepdim=True)
    denominator = n_samples - 1 if unbiased else n_samples
    covariance_trace = torch.sum(centered * centered).item() / denominator
    gram = centered @ centered.T / denominator
    gram = (gram + gram.T) * 0.5

    identity = torch.eye(n_samples, dtype=torch.float64)
    sign, logabsdet = torch.linalg.slogdet(identity + coefficient * gram)
    if sign.item() <= 0 or not torch.isfinite(logabsdet):
        raise RuntimeError("I + coefficient * covariance is not numerically positive definite")

    rank = int(torch.linalg.matrix_rank(centered).item())
    return CovarianceLogDet(
        n_samples=n_samples,
        dimension=dimension,
        empirical_rank=rank,
        coefficient=coefficient,
        covariance_trace=float(covariance_trace),
        second_moment=float(second_moment),
        logdet=float(logabsdet.item()),
    )
