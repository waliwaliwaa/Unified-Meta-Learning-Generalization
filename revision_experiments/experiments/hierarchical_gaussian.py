from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from meta_bounds.trajectory import AlternatingBoundTracker


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def bounded_loss(parameter: torch.Tensor, samples: torch.Tensor, scale: float) -> torch.Tensor:
    """Smooth loss in [0, 1), averaged over samples."""

    squared = torch.sum((samples - parameter.unsqueeze(0)) ** 2, dim=-1)
    return torch.mean(1.0 - torch.exp(-squared / (2.0 * scale**2)))


def sample_task_means(
    count: int,
    dimension: int,
    task_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    return task_std * torch.randn(count, dimension, generator=generator)


def sample_observations(
    means: torch.Tensor,
    n_samples: int,
    observation_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    noise = observation_std * torch.randn(
        means.shape[0], n_samples, means.shape[1], generator=generator
    )
    return means[:, None, :] + noise


def adapt(
    meta_parameter: torch.Tensor,
    support: torch.Tensor,
    inner_lr: float,
    loss_scale: float,
    *,
    create_graph: bool,
    noise_std: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    support_loss = bounded_loss(meta_parameter, support, loss_scale)
    gradient = torch.autograd.grad(
        support_loss, meta_parameter, create_graph=create_graph
    )[0]
    noise = noise_std * torch.randn(
        meta_parameter.shape, generator=generator, dtype=meta_parameter.dtype
    )
    return meta_parameter - inner_lr * gradient + noise, gradient


def outer_gradient(
    meta_parameter: torch.Tensor,
    support_batch: torch.Tensor,
    query_batch: torch.Tensor,
    *,
    inner_lr: float,
    inner_noise_std: float,
    loss_scale: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    losses = []
    for support, query in zip(support_batch, query_batch):
        adapted, _ = adapt(
            meta_parameter,
            support,
            inner_lr,
            loss_scale,
            create_graph=True,
            noise_std=inner_noise_std,
            generator=generator,
        )
        losses.append(bounded_loss(adapted, query, loss_scale))
    meta_loss = torch.stack(losses).mean()
    gradient = torch.autograd.grad(meta_loss, meta_parameter)[0]
    return meta_loss.detach(), gradient.detach()


def estimate_gradient_samples(
    meta_parameter: torch.Tensor,
    train_task_means: torch.Tensor,
    *,
    meta_batch_size: int,
    m_support: int,
    m_query: int,
    observation_std: float,
    inner_lr: float,
    inner_noise_std: float,
    loss_scale: float,
    mc_samples: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    inner_samples = []
    outer_samples = []
    n_tasks = train_task_means.shape[0]

    for _ in range(mc_samples):
        task_indices = torch.randperm(n_tasks, generator=generator)[:meta_batch_size]
        means = train_task_means[task_indices]
        support = sample_observations(means, m_support, observation_std, generator)
        query = sample_observations(means, m_query, observation_std, generator)

        joint_inner = []
        for task_support in support:
            probe = meta_parameter.detach().clone().requires_grad_(True)
            loss = bounded_loss(probe, task_support, loss_scale)
            gradient = torch.autograd.grad(loss, probe)[0]
            joint_inner.append(gradient.detach())
        inner_samples.append(torch.cat(joint_inner))

        probe = meta_parameter.detach().clone().requires_grad_(True)
        _, gradient = outer_gradient(
            probe,
            support,
            query,
            inner_lr=inner_lr,
            inner_noise_std=inner_noise_std,
            loss_scale=loss_scale,
            generator=generator,
        )
        outer_samples.append(gradient)

    return torch.stack(inner_samples), torch.stack(outer_samples)


def evaluate_risk(
    meta_parameter: torch.Tensor,
    task_means: torch.Tensor,
    *,
    m_support: int,
    m_query: int,
    observation_std: float,
    inner_lr: float,
    loss_scale: float,
    generator: torch.Generator,
) -> float:
    support = sample_observations(task_means, m_support, observation_std, generator)
    query = sample_observations(task_means, m_query, observation_std, generator)
    losses = []
    for task_support, task_query in zip(support, query):
        probe = meta_parameter.detach().clone().requires_grad_(True)
        adapted, _ = adapt(
            probe,
            task_support,
            inner_lr,
            loss_scale,
            create_graph=False,
            noise_std=0.0,
            generator=generator,
        )
        losses.append(bounded_loss(adapted.detach(), task_query, loss_scale))
    return float(torch.stack(losses).mean().item())


def write_history(path: Path, records: list[dict[str, float]]) -> None:
    fields = list(records[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def plot_history(path: Path, records: list[dict[str, float]]) -> None:
    steps = [row["step"] for row in records]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(steps, [row["empirical_risk"] for row in records], marker="o", label="meta-train risk")
    axes[0].plot(steps, [row["population_risk"] for row in records], marker="o", label="unseen-task risk")
    axes[0].plot(steps, [row["observed_gap"] for row in records], marker="o", label="absolute gap")
    axes[0].set_xlabel("outer update")
    axes[0].set_ylabel("bounded loss")
    axes[0].set_title("Meta-generalization")
    axes[0].legend()

    axes[1].plot(steps, [row["covariance_bound"] for row in records], marker="o", label="covariance log-det")
    axes[1].plot(steps, [row["trace_relaxation"] for row in records], marker="o", label="trace relaxation")
    axes[1].plot(
        steps,
        [row["gradient_second_moment_proxy"] for row in records],
        marker="o",
        label="gradient second-moment proxy",
    )
    axes[1].plot(steps, [row["observed_gap"] for row in records], color="black", linestyle="--", label="observed gap")
    axes[1].set_xlabel("outer update")
    axes[1].set_ylabel("cumulative plug-in estimate")
    axes[1].set_title("Training dynamics")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> list[dict[str, float]]:
    generator = seed_everything(args.seed)
    train_task_means = sample_task_means(
        args.n_train_tasks, args.dimension, args.task_std, generator
    )
    meta_parameter = torch.zeros(
        args.dimension, dtype=torch.float64, requires_grad=True
    )

    tracker = AlternatingBoundTracker(
        n_tasks=args.n_train_tasks,
        m_query=args.m_query,
    )
    inner_coefficient = args.inner_lr**2 / args.inner_noise_var
    outer_coefficient = args.outer_lr**2 / args.outer_noise_var
    inner_noise_std = math.sqrt(args.inner_noise_var)
    outer_noise_std = math.sqrt(args.outer_noise_var)
    records: list[dict[str, float]] = []

    for step in range(1, args.steps + 1):
        indices = torch.randperm(args.n_train_tasks, generator=generator)[
            : args.meta_batch_size
        ]
        means = train_task_means[indices]
        support = sample_observations(
            means, args.m_support, args.observation_std, generator
        )
        query = sample_observations(
            means, args.m_query, args.observation_std, generator
        )
        _, gradient = outer_gradient(
            meta_parameter,
            support,
            query,
            inner_lr=args.inner_lr,
            inner_noise_std=inner_noise_std,
            loss_scale=args.loss_scale,
            generator=generator,
        )
        with torch.no_grad():
            update_noise = outer_noise_std * torch.randn(
                meta_parameter.shape,
                generator=generator,
                dtype=meta_parameter.dtype,
            )
            meta_parameter -= args.outer_lr * gradient
            meta_parameter += update_noise

        if step % args.measure_every != 0 and step != args.steps:
            continue

        inner_samples, outer_samples = estimate_gradient_samples(
            meta_parameter,
            train_task_means,
            meta_batch_size=args.meta_batch_size,
            m_support=args.m_support,
            m_query=args.m_query,
            observation_std=args.observation_std,
            inner_lr=args.inner_lr,
            inner_noise_std=inner_noise_std,
            loss_scale=args.loss_scale,
            mc_samples=args.mc_samples,
            generator=generator,
        )
        step_weight = (
            args.measure_every
            if step % args.measure_every == 0
            else step % args.measure_every
        )
        estimate = tracker.add(
            step=step,
            inner_samples=inner_samples,
            outer_samples=outer_samples,
            inner_coefficient=inner_coefficient,
            outer_coefficient=outer_coefficient,
            step_weight=step_weight,
        )

        empirical_risk = evaluate_risk(
            meta_parameter,
            train_task_means,
            m_support=args.m_support,
            m_query=args.m_query,
            observation_std=args.observation_std,
            inner_lr=args.inner_lr,
            loss_scale=args.loss_scale,
            generator=generator,
        )
        test_task_means = sample_task_means(
            args.n_test_tasks, args.dimension, args.task_std, generator
        )
        population_risk = evaluate_risk(
            meta_parameter,
            test_task_means,
            m_support=args.m_support,
            m_query=args.m_query,
            observation_std=args.observation_std,
            inner_lr=args.inner_lr,
            loss_scale=args.loss_scale,
            generator=generator,
        )
        records.append(
            {
                "step": float(step),
                "empirical_risk": empirical_risk,
                "population_risk": population_risk,
                "observed_gap": abs(population_risk - empirical_risk),
                "covariance_bound": estimate.covariance_bound,
                "trace_relaxation": estimate.trace_relaxation,
                "gradient_second_moment_proxy": estimate.gradient_second_moment_proxy,
                "inner_logdet": estimate.inner.logdet,
                "outer_logdet": estimate.outer.logdet,
                "inner_rank": float(estimate.inner.empirical_rank),
                "outer_rank": float(estimate.outer.empirical_rank),
            }
        )

    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--measure-every", type=int, default=5)
    parser.add_argument("--mc-samples", type=int, default=32)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--n-train-tasks", type=int, default=64)
    parser.add_argument("--n-test-tasks", type=int, default=256)
    parser.add_argument("--meta-batch-size", type=int, default=4)
    parser.add_argument("--m-support", type=int, default=8)
    parser.add_argument("--m-query", type=int, default=8)
    parser.add_argument("--task-std", type=float, default=1.5)
    parser.add_argument("--observation-std", type=float, default=0.4)
    parser.add_argument("--loss-scale", type=float, default=2.0)
    parser.add_argument("--inner-lr", type=float, default=0.4)
    parser.add_argument("--outer-lr", type=float, default=0.05)
    parser.add_argument("--inner-noise-var", type=float, default=1e-3)
    parser.add_argument("--outer-noise-var", type=float, default=1e-4)
    args = parser.parse_args()
    if args.inner_noise_var <= 0 or args.outer_noise_var <= 0:
        parser.error("noise variances must be positive for the trajectory bound")
    if args.measure_every <= 0 or args.steps <= 0:
        parser.error("steps and measure-every must be positive")
    if args.meta_batch_size > args.n_train_tasks:
        parser.error("meta-batch-size cannot exceed n-train-tasks")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = run(args)
    write_history(args.output_dir / "history.csv", records)
    plot_history(args.output_dir / "training_dynamics.png", records)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(records[-1], indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(records[-1], sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
