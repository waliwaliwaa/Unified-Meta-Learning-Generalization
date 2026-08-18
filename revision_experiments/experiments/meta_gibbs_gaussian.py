from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def gaussian_meta_gibbs(
    *,
    n_tasks: int,
    within_task_samples: int,
    task_variance: float,
    observation_variance: float,
    prior_variance: float,
    inverse_temperature: float,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    """Matched task-level Gibbs experiment with an exact Bu identity.

    A task has latent mean ``mu ~ N(0, task_variance)`` and observations
    ``z | mu ~ N(mu, observation_variance)``. Its sufficient statistic is the
    support mean ``x``, whose marginal variance is
    ``v = task_variance + observation_variance / within_task_samples``.

    The meta posterior is

    ``q(u|x_1:n) ∝ N(u;0,prior_variance)
                   exp[-beta/n sum_i (u-x_i)^2/(2v)]``.

    This is a genuine Gibbs posterior over a dataset of tasks. For this linear
    Gaussian channel, symmetrized-KL information is analytic and the Gibbs
    identity is ``expected_gap = I_SKL(U;S) / beta``.
    """

    if min(
        n_tasks,
        within_task_samples,
        repetitions,
        task_variance,
        observation_variance,
        prior_variance,
        inverse_temperature,
    ) <= 0:
        raise ValueError("all counts, variances, and beta must be positive")

    statistic_variance = task_variance + observation_variance / within_task_samples
    posterior_variance = 1.0 / (
        1.0 / prior_variance + inverse_temperature / statistic_variance
    )
    coefficient_per_task = (
        posterior_variance
        * inverse_temperature
        / (statistic_variance * n_tasks)
    )
    explained_variance = (
        n_tasks * coefficient_per_task**2 * statistic_variance
    )
    marginal_output_variance = posterior_variance + explained_variance
    multiple_correlation_squared = explained_variance / marginal_output_variance
    symmetrized_kl_information = (
        multiple_correlation_squared / (1.0 - multiple_correlation_squared)
    )
    exact_gap = coefficient_per_task
    exact_gap *= statistic_variance / statistic_variance
    bu_identity_value = symmetrized_kl_information / inverse_temperature

    generator = np.random.default_rng(seed)
    batch_size = min(repetitions, 10000)
    gaps = []
    remaining = repetitions
    while remaining:
        count = min(batch_size, remaining)
        task_statistics = generator.normal(
            0.0, math.sqrt(statistic_variance), size=(count, n_tasks)
        )
        posterior_means = coefficient_per_task * task_statistics.sum(axis=1)
        outputs = posterior_means + generator.normal(
            0.0, math.sqrt(posterior_variance), size=count
        )
        population_risk = (
            outputs**2 + statistic_variance
        ) / (2.0 * statistic_variance)
        empirical_risk = np.mean(
            (outputs[:, None] - task_statistics) ** 2, axis=1
        ) / (2.0 * statistic_variance)
        gaps.append(population_risk - empirical_risk)
        remaining -= count
    samples = np.concatenate(gaps)
    mc_gap = float(samples.mean())
    mc_standard_error = float(samples.std(ddof=1) / math.sqrt(repetitions))
    return {
        "n_tasks": float(n_tasks),
        "within_task_samples": float(within_task_samples),
        "inverse_temperature": float(inverse_temperature),
        "task_statistic_variance": statistic_variance,
        "posterior_variance": posterior_variance,
        "multiple_correlation_squared": multiple_correlation_squared,
        "symmetrized_kl_information_nats": symmetrized_kl_information,
        "bu_identity_gap": bu_identity_value,
        "analytic_expected_gap": exact_gap,
        "monte_carlo_gap": mc_gap,
        "monte_carlo_standard_error": mc_standard_error,
        "monte_carlo_ci95_low": mc_gap - 1.96 * mc_standard_error,
        "monte_carlo_ci95_high": mc_gap + 1.96 * mc_standard_error,
        "identity_absolute_error": abs(bu_identity_value - exact_gap),
        "monte_carlo_absolute_error": abs(mc_gap - exact_gap),
    }


def parse_int_grid(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_grid(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-tasks", default="8,16,32,64")
    parser.add_argument("--betas", default="0.5,1,2,4")
    parser.add_argument("--within-task-samples", type=int, default=5)
    parser.add_argument("--task-variance", type=float, default=1.0)
    parser.add_argument("--observation-variance", type=float, default=1.0)
    parser.add_argument("--prior-variance", type=float, default=4.0)
    parser.add_argument("--repetitions", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n_grid = parse_int_grid(args.n_tasks)
    beta_grid = parse_float_grid(args.betas)
    records = []
    for n_tasks in n_grid:
        for beta in beta_grid:
            record = gaussian_meta_gibbs(
                n_tasks=n_tasks,
                within_task_samples=args.within_task_samples,
                task_variance=args.task_variance,
                observation_variance=args.observation_variance,
                prior_variance=args.prior_variance,
                inverse_temperature=beta,
                repetitions=args.repetitions,
                seed=args.seed + 1009 * n_tasks + int(round(100 * beta)),
            )
            records.append(record)
            print(json.dumps(record, sort_keys=True))

    with (args.output_dir / "results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for beta in beta_grid:
        rows = [row for row in records if row["inverse_temperature"] == beta]
        axes[0].plot(
            [row["n_tasks"] for row in rows],
            [row["analytic_expected_gap"] for row in rows],
            marker="o",
            label=f"beta={beta:g}",
        )
        axes[0].errorbar(
            [row["n_tasks"] for row in rows],
            [row["monte_carlo_gap"] for row in rows],
            yerr=[1.96 * row["monte_carlo_standard_error"] for row in rows],
            fmt="x",
            color=axes[0].lines[-1].get_color(),
        )
    axes[0].set(
        xlabel="number of meta-training tasks",
        ylabel="expected meta-generalization gap",
        title="Meta-Gibbs gap: analytic line, MC crosses",
    )
    axes[0].legend(fontsize=8)

    identity = [row["bu_identity_gap"] for row in records]
    analytic = [row["analytic_expected_gap"] for row in records]
    axes[1].scatter(analytic, identity)
    maximum = max(analytic + identity)
    axes[1].plot([0.0, maximum], [0.0, maximum], linestyle="--", color="black")
    axes[1].set(
        xlabel="analytic expected gap",
        ylabel="I_SKL(U;S) / beta",
        title="Bu symmetrized-KL Gibbs identity",
    )
    fig.tight_layout()
    fig.savefig(args.output_dir / "meta_gibbs_identity.png", dpi=180)
    plt.close(fig)

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    summary = {
        "config": config,
        "maximum_identity_absolute_error": max(
            row["identity_absolute_error"] for row in records
        ),
        "maximum_mc_z_score": max(
            row["monte_carlo_absolute_error"]
            / max(row["monte_carlo_standard_error"], 1e-15)
            for row in records
        ),
        "interpretation": (
            "Task-level conjugate Meta-Gibbs; exact symmetrized-KL identity, "
            "not applied to MAML/Meta-SGLD checkpoints."
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
