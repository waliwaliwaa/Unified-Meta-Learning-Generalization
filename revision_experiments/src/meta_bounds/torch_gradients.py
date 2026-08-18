from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch


def flatten_gradients(
    gradients: Iterable[torch.Tensor | None],
    *,
    allow_none: bool = False,
) -> torch.Tensor:
    """Flatten one gradient vector without crossing sample or task axes."""

    pieces = []
    for index, gradient in enumerate(gradients):
        if gradient is None:
            if allow_none:
                continue
            raise ValueError(f"gradient {index} is None")
        if not torch.isfinite(gradient).all():
            raise ValueError(f"gradient {index} contains NaN or infinity")
        pieces.append(gradient.detach().reshape(-1).to(device="cpu"))
    if not pieces:
        raise ValueError("no gradients were provided")
    return torch.cat(pieces)


def concatenate_task_gradients(
    task_gradients: Sequence[Iterable[torch.Tensor | None]],
) -> torch.Tensor:
    """Create the joint inner-gradient vector for one Monte Carlo draw.

    Theorem 19 uses a vector with dimension ``|I_t| * d`` for the inner term.
    Therefore task gradients are concatenated within a draw. Independent draws
    are stacked later to form the Monte Carlo sample axis.
    """

    if not task_gradients:
        raise ValueError("task_gradients must be non-empty")
    flattened = [flatten_gradients(gradients) for gradients in task_gradients]
    dimensions = {gradient.numel() for gradient in flattened}
    if len(dimensions) != 1:
        raise ValueError("all tasks must have the same parameter dimension")
    return torch.cat(flattened)


@dataclass
class GradientSampleBuffer:
    """Collect frozen-state Monte Carlo gradients for one trajectory step."""

    inner: list[torch.Tensor] = field(default_factory=list)
    outer: list[torch.Tensor] = field(default_factory=list)

    def add_inner_draw(
        self,
        task_gradients: Sequence[Iterable[torch.Tensor | None]],
    ) -> None:
        self.inner.append(concatenate_task_gradients(task_gradients))

    def add_outer_draw(self, gradients: Iterable[torch.Tensor | None]) -> None:
        self.outer.append(flatten_gradients(gradients))

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.inner) < 2 or len(self.outer) < 2:
            raise ValueError("at least two inner and two outer draws are required")
        inner_dimensions = {sample.numel() for sample in self.inner}
        outer_dimensions = {sample.numel() for sample in self.outer}
        if len(inner_dimensions) != 1 or len(outer_dimensions) != 1:
            raise ValueError("gradient dimensions changed between Monte Carlo draws")
        return torch.stack(self.inner), torch.stack(self.outer)
