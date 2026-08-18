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

from meta_bounds.binary_kl import (
    midpoint_binary_kl,
    midpoint_kl_gap_bound,
)


LOG2 = math.log(2.0)
LOG4 = math.log(4.0)


def parse_int_grid(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or min(values) <= 0:
        raise ValueError("integer grids must contain positive values")
    return values


def parse_modes(value: str) -> list[str]:
    modes = [item.strip() for item in value.split(",") if item.strip()]
    allowed = {"per_task", "fixed_total"}
    unknown = set(modes) - allowed
    if not modes or unknown:
        raise ValueError(f"unknown capacity modes: {sorted(unknown)}")
    return modes


def sigmoid(value: np.ndarray) -> np.ndarray:
    positive = value >= 0
    output = np.empty_like(value, dtype=np.float64)
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exponential = np.exp(value[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def categorical_kl(rows: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Row-wise categorical KL with the convention 0 log 0 = 0."""

    rows = np.asarray(rows, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    safe_rows = np.maximum(rows, tiny)
    safe_reference = np.maximum(reference, tiny)
    terms = np.where(
        rows > 0.0, rows * (np.log(safe_rows) - np.log(safe_reference)), 0.0
    )
    return terms.sum(axis=-1)


def joint_output_probabilities(
    selected_means: np.ndarray,
    *,
    within_task_samples: int,
    beta_inner: float,
    beta_outer: float,
    coupling: float,
    capacity_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P(U) and P(W_i=1 | U) for a binary hierarchical Meta-Gibbs rule."""

    n_tasks = selected_means.shape[1]
    if capacity_mode == "per_task":
        effective_inner_beta = beta_inner
    elif capacity_mode == "fixed_total":
        # A fixed total adaptation budget. This is an explicit algorithmic
        # capacity control, not a consequence of finite parameter dimension.
        effective_inner_beta = beta_inner / math.sqrt(
            float(n_tasks * within_task_samples)
        )
    else:
        raise ValueError(f"unknown capacity mode: {capacity_mode}")

    loss_zero = selected_means
    loss_one = 1.0 - selected_means
    delta_u0 = loss_one + coupling - loss_zero
    delta_u1 = loss_one - (loss_zero + coupling)
    p_w1_u0 = sigmoid(-effective_inner_beta * delta_u0)
    p_w1_u1 = sigmoid(-effective_inner_beta * delta_u1)

    risk_u0 = p_w1_u0 * loss_one + (1.0 - p_w1_u0) * loss_zero
    risk_u1 = p_w1_u1 * loss_one + (1.0 - p_w1_u1) * loss_zero
    logit_u1 = -beta_outer * (
        risk_u1.mean(axis=1) - risk_u0.mean(axis=1)
    )
    p_u1 = sigmoid(logit_u1)
    p_u = np.stack([1.0 - p_u1, p_u1], axis=1)
    return p_u, p_w1_u0, p_w1_u1


def pair_joint_probabilities(
    p_u: np.ndarray,
    p_w1_u0: np.ndarray,
    p_w1_u1: np.ndarray,
    task_index: int,
) -> np.ndarray:
    """P((U,W_i) | selector mask, supersample), ordered 00,01,10,11."""

    probabilities = np.empty((p_u.shape[0], 4), dtype=np.float64)
    probabilities[:, 0] = p_u[:, 0] * (
        1.0 - p_w1_u0[:, task_index]
    )
    probabilities[:, 1] = p_u[:, 0] * p_w1_u0[:, task_index]
    probabilities[:, 2] = p_u[:, 1] * (
        1.0 - p_w1_u1[:, task_index]
    )
    probabilities[:, 3] = p_u[:, 1] * p_w1_u1[:, task_index]
    return probabilities


def estimate_pair_cmi(
    joint_probabilities: np.ndarray,
    task_selectors: np.ndarray,
    sample_selectors: np.ndarray,
    *,
    task_index: int,
    sample_index: int,
) -> float:
    """Estimate I(U,W_i; S_i,S_j | T) by integrating other selector bits."""

    pair_code = (
        2 * task_selectors[:, task_index]
        + sample_selectors[:, sample_index]
    )
    marginal = joint_probabilities.mean(axis=0)
    conditional = []
    for code in range(4):
        mask = pair_code == code
        if not np.any(mask):
            raise RuntimeError("selector sampling missed a pair state")
        conditional.append(joint_probabilities[mask].mean(axis=0))
    conditional_array = np.stack(conditional)
    return float(
        0.25
        * categorical_kl(conditional_array, marginal).sum()
    )


def sample_supersample(
    generator: np.random.Generator,
    *,
    n_tasks: int,
    within_task_samples: int,
    task_alpha: float,
    task_beta: float,
) -> np.ndarray:
    task_probabilities = generator.beta(
        task_alpha, task_beta, size=(n_tasks, 2)
    )
    probabilities = task_probabilities[:, :, None, None]
    return generator.binomial(
        1,
        probabilities,
        size=(n_tasks, 2, within_task_samples, 2),
    ).astype(np.int8)


def selected_and_complement_means(
    supersample: np.ndarray,
    task_selectors: np.ndarray,
    sample_selectors: np.ndarray,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_masks, n_tasks = task_selectors.shape
    within_task_samples = sample_selectors.shape[1]
    task_axis = np.arange(n_tasks)[None, :, None]
    sample_axis = np.arange(within_task_samples)[None, None, :]
    selected_parts = []
    complement_parts = []
    for start in range(0, n_masks, batch_size):
        stop = min(start + batch_size, n_masks)
        task_bits = task_selectors[start:stop, :, None]
        sample_bits = sample_selectors[start:stop, None, :]
        selected = supersample[
            task_axis, task_bits, sample_axis, sample_bits
        ]
        complement = supersample[
            task_axis,
            1 - task_bits,
            sample_axis,
            1 - sample_bits,
        ]
        selected_parts.append(selected.mean(axis=2))
        complement_parts.append(complement.mean(axis=2))
    return np.concatenate(selected_parts), np.concatenate(complement_parts)


def expected_risks(
    p_u: np.ndarray,
    p_w1_u0: np.ndarray,
    p_w1_u1: np.ndarray,
    selected_means: np.ndarray,
    complement_means: np.ndarray,
) -> tuple[float, float]:
    marginal_w1 = (
        p_u[:, 0, None] * p_w1_u0
        + p_u[:, 1, None] * p_w1_u1
    )

    def risk(data_means: np.ndarray) -> float:
        expected = (
            marginal_w1 * (1.0 - data_means)
            + (1.0 - marginal_w1) * data_means
        )
        return float(expected.mean())

    return risk(selected_means), risk(complement_means)


def deterministic_overlap_counterexample(
    n_tasks: int, within_task_samples: int
) -> dict[str, float]:
    """Exact counterexample to the proposed overlapping-pair chain-rule step."""

    pairwise_sum = 2.0 * n_tasks * within_task_samples * LOG2
    global_mi = (n_tasks + within_task_samples) * LOG2
    return {
        "revealer_pairwise_sum_nats": pairwise_sum,
        "revealer_global_mi_nats": global_mi,
        "revealer_pairwise_to_global_ratio": pairwise_sum / global_mi,
    }


def run_configuration(
    *,
    n_tasks: int,
    within_task_samples: int,
    seed: int,
    selector_samples: int,
    pair_samples: int,
    selector_batch_size: int,
    task_alpha: float,
    task_beta: float,
    beta_inner: float,
    beta_outer: float,
    coupling: float,
    capacity_mode: str,
) -> dict[str, float | str]:
    if selector_samples < 16:
        raise ValueError("selector_samples must be at least 16")
    generator = np.random.default_rng(seed)
    supersample = sample_supersample(
        generator,
        n_tasks=n_tasks,
        within_task_samples=within_task_samples,
        task_alpha=task_alpha,
        task_beta=task_beta,
    )
    task_selectors = generator.integers(
        0, 2, size=(selector_samples, n_tasks), dtype=np.int8
    )
    sample_selectors = generator.integers(
        0,
        2,
        size=(selector_samples, within_task_samples),
        dtype=np.int8,
    )
    selected_means, complement_means = selected_and_complement_means(
        supersample,
        task_selectors,
        sample_selectors,
        batch_size=selector_batch_size,
    )
    p_u, p_w1_u0, p_w1_u1 = joint_output_probabilities(
        selected_means,
        within_task_samples=within_task_samples,
        beta_inner=beta_inner,
        beta_outer=beta_outer,
        coupling=coupling,
        capacity_mode=capacity_mode,
    )
    empirical_risk, population_risk = expected_risks(
        p_u,
        p_w1_u0,
        p_w1_u1,
        selected_means,
        complement_means,
    )

    n_pairs = n_tasks * within_task_samples
    sampled_flat_pairs = generator.integers(
        0, n_pairs, size=min(pair_samples, n_pairs)
    )
    pair_cmis = []
    global_output_cmis = []
    for flat_index in sampled_flat_pairs:
        task_index = int(flat_index // within_task_samples)
        sample_index = int(flat_index % within_task_samples)
        joint = pair_joint_probabilities(
            p_u, p_w1_u0, p_w1_u1, task_index
        )
        pair_cmis.append(
            estimate_pair_cmi(
                joint,
                task_selectors,
                sample_selectors,
                task_index=task_index,
                sample_index=sample_index,
            )
        )
        marginal = joint.mean(axis=0)
        global_output_cmis.append(
            float(categorical_kl(joint, marginal).mean())
        )

    pair_cmi_mean = float(np.mean(pair_cmis))
    pair_cmi_standard_error = (
        float(np.std(pair_cmis, ddof=1) / math.sqrt(len(pair_cmis)))
        if len(pair_cmis) > 1
        else 0.0
    )
    aggregate_information = n_pairs * pair_cmi_mean
    normalized_rhs = pair_cmi_mean
    kl_lhs = midpoint_binary_kl(empirical_risk, population_risk)
    raw_gap = abs(population_risk - empirical_risk)
    inverted_gap_bound = midpoint_kl_gap_bound(
        empirical_risk, normalized_rhs
    )
    pinsker_gap_bound = min(1.0, math.sqrt(2.0 * normalized_rhs))
    result: dict[str, float | str] = {
        "capacity_mode": capacity_mode,
        "seed": float(seed),
        "n_tasks": float(n_tasks),
        "within_task_samples": float(within_task_samples),
        "nm": float(n_pairs),
        "selector_samples": float(selector_samples),
        "sampled_pairs": float(len(pair_cmis)),
        "empirical_risk": empirical_risk,
        "population_risk": population_risk,
        "raw_gap": raw_gap,
        "binary_kl_lhs": kl_lhs,
        "pair_cmi_mean_nats": pair_cmi_mean,
        "pair_cmi_pair_sampling_se": pair_cmi_standard_error,
        "aggregate_pairwise_cmi_nats": aggregate_information,
        "normalized_rhs_nats": normalized_rhs,
        "binary_kl_valid": float(kl_lhs <= normalized_rhs + 5e-4),
        "binary_kl_slack": normalized_rhs - kl_lhs,
        "kl_inverted_gap_bound": inverted_gap_bound,
        "pinsker_gap_bound": pinsker_gap_bound,
        "mean_full_mask_cmi_for_sampled_outputs_nats": float(
            np.mean(global_output_cmis)
        ),
        "pair_cmi_entropy_ceiling_nats": LOG4,
        "selector_entropy_ceiling_nats": (
            n_tasks + within_task_samples
        )
        * LOG2,
    }
    result.update(
        deterministic_overlap_counterexample(
            n_tasks, within_task_samples
        )
    )
    return result


def summarize_records(
    records: list[dict[str, float | str]]
) -> list[dict[str, float | str]]:
    metrics = [
        "empirical_risk",
        "population_risk",
        "raw_gap",
        "binary_kl_lhs",
        "pair_cmi_mean_nats",
        "aggregate_pairwise_cmi_nats",
        "normalized_rhs_nats",
        "binary_kl_valid",
        "binary_kl_slack",
        "kl_inverted_gap_bound",
        "pinsker_gap_bound",
        "mean_full_mask_cmi_for_sampled_outputs_nats",
    ]
    keys = sorted(
        {
            (
                str(record["capacity_mode"]),
                int(float(record["n_tasks"])),
                int(float(record["within_task_samples"])),
            )
            for record in records
        }
    )
    summaries: list[dict[str, float | str]] = []
    for mode, n_tasks, within_task_samples in keys:
        rows = [
            row
            for row in records
            if row["capacity_mode"] == mode
            and int(float(row["n_tasks"])) == n_tasks
            and int(float(row["within_task_samples"]))
            == within_task_samples
        ]
        summary: dict[str, float | str] = {
            "capacity_mode": mode,
            "n_tasks": float(n_tasks),
            "within_task_samples": float(within_task_samples),
            "nm": float(n_tasks * within_task_samples),
            "n_seeds": float(len(rows)),
        }
        for metric in metrics:
            values = np.asarray(
                [float(row[metric]) for row in rows], dtype=np.float64
            )
            summary[f"{metric}_mean"] = float(values.mean())
            if len(values) > 1:
                ci = 1.96 * values.std(ddof=1) / math.sqrt(len(values))
            else:
                ci = 0.0
            summary[f"{metric}_ci95"] = float(ci)
        summaries.append(summary)
    return summaries


def fit_capacity_exponents(
    summaries: list[dict[str, float | str]], mode: str
) -> dict[str, dict[str, float]]:
    rows = [row for row in summaries if row["capacity_mode"] == mode]
    design = np.column_stack(
        [
            np.ones(len(rows)),
            np.log([float(row["n_tasks"]) for row in rows]),
            np.log(
                [float(row["within_task_samples"]) for row in rows]
            ),
        ]
    )
    output: dict[str, dict[str, float]] = {}
    for metric in (
        "aggregate_pairwise_cmi_nats_mean",
        "normalized_rhs_nats_mean",
        "binary_kl_lhs_mean",
        "raw_gap_mean",
    ):
        values = np.asarray(
            [max(float(row[metric]), 1e-15) for row in rows]
        )
        coefficients, _, _, _ = np.linalg.lstsq(
            design, np.log(values), rcond=None
        )
        fitted = design @ coefficients
        residual = np.log(values) - fitted
        total = np.log(values) - np.log(values).mean()
        r_squared = 1.0 - float(residual @ residual) / max(
            float(total @ total), 1e-15
        )
        output[metric] = {
            "intercept": float(coefficients[0]),
            "n_exponent": float(coefficients[1]),
            "m_exponent": float(coefficients[2]),
            "r_squared": r_squared,
        }
    return output


def write_csv(
    path: Path, rows: list[dict[str, float | str]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_mode(
    path: Path,
    summaries: list[dict[str, float | str]],
    mode: str,
) -> None:
    rows = [row for row in summaries if row["capacity_mode"] == mode]
    n_values = sorted({int(float(row["n_tasks"])) for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))

    def log_safe_yerr(
        means: list[float], intervals: list[float]
    ) -> np.ndarray:
        lower = [
            min(interval, 0.95 * mean)
            for mean, interval in zip(means, intervals)
        ]
        return np.asarray([lower, intervals], dtype=np.float64)

    for n_tasks in n_values:
        group = sorted(
            [
                row
                for row in rows
                if int(float(row["n_tasks"])) == n_tasks
            ],
            key=lambda row: float(row["within_task_samples"]),
        )
        nm = [float(row["nm"]) for row in group]
        aggregate_means = [
            float(row["aggregate_pairwise_cmi_nats_mean"])
            for row in group
        ]
        aggregate_intervals = [
            float(row["aggregate_pairwise_cmi_nats_ci95"])
            for row in group
        ]
        axes[0, 0].errorbar(
            nm,
            aggregate_means,
            yerr=log_safe_yerr(
                aggregate_means, aggregate_intervals
            ),
            marker="o",
            label=f"n={n_tasks}",
        )
        rhs_means = [
            float(row["normalized_rhs_nats_mean"]) for row in group
        ]
        rhs_intervals = [
            float(row["normalized_rhs_nats_ci95"]) for row in group
        ]
        axes[0, 1].errorbar(
            nm,
            rhs_means,
            yerr=log_safe_yerr(rhs_means, rhs_intervals),
            marker="o",
            label=f"n={n_tasks}",
        )
        axes[1, 0].plot(
            nm,
            [float(row["binary_kl_lhs_mean"]) for row in group],
            marker="o",
            label=f"KL lhs, n={n_tasks}",
        )
        axes[1, 0].plot(
            nm,
            [float(row["normalized_rhs_nats_mean"]) for row in group],
            marker="x",
            linestyle="--",
            label=f"rhs, n={n_tasks}",
        )
        axes[1, 1].plot(
            nm,
            [float(row["raw_gap_mean"]) for row in group],
            marker="o",
            label=f"gap, n={n_tasks}",
        )
        axes[1, 1].plot(
            nm,
            [
                float(row["kl_inverted_gap_bound_mean"])
                for row in group
            ],
            marker="x",
            linestyle="--",
            label=f"KL inverse, n={n_tasks}",
        )

    reference_x = np.geomspace(
        min(float(row["nm"]) for row in rows),
        max(float(row["nm"]) for row in rows),
        100,
    )
    rhs_anchor = max(
        float(row["normalized_rhs_nats_mean"]) for row in rows
    )
    gap_anchor = max(float(row["raw_gap_mean"]) for row in rows)
    axes[0, 1].plot(
        reference_x,
        rhs_anchor * (reference_x / reference_x[0]) ** -1.0,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label="slope -1",
    )
    axes[1, 1].plot(
        reference_x,
        gap_anchor * (reference_x / reference_x[0]) ** -0.5,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label="slope -1/2",
    )

    for axis in axes.flat:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.25)
        axis.set_xlabel("n m")
    axes[0, 0].set_ylabel("nats")
    axes[0, 0].set_title(r"$A_{n,m}$: aggregate samplewise CMI")
    axes[0, 1].set_ylabel("nats")
    axes[0, 1].set_title(r"$B_{n,m}=A_{n,m}/(nm)$")
    axes[1, 0].set_ylabel("binary KL")
    axes[1, 0].set_title("Theorem quantity: LHS and CMI RHS")
    axes[1, 1].set_ylabel("risk scale")
    axes[1, 1].set_title("Raw gap and exact binary-KL inversion")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].legend(fontsize=6, ncol=2)
    axes[1, 1].legend(fontsize=6, ncol=2)
    fig.suptitle(
        "Hierarchical binary Meta-Gibbs selector audit "
        f"({mode.replace('_', ' ')})"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-tasks", default="8,16,32,64")
    parser.add_argument("--within-task-samples", default="2,4,8,16")
    parser.add_argument(
        "--seeds", default="2026,2027,2028,2029,2030"
    )
    parser.add_argument(
        "--capacity-modes", default="per_task,fixed_total"
    )
    parser.add_argument("--selector-samples", type=int, default=16384)
    parser.add_argument("--pair-samples", type=int, default=16)
    parser.add_argument("--selector-batch-size", type=int, default=2048)
    parser.add_argument("--task-alpha", type=float, default=2.0)
    parser.add_argument("--task-beta", type=float, default=2.0)
    parser.add_argument("--beta-inner", type=float, default=8.0)
    parser.add_argument("--beta-outer", type=float, default=8.0)
    parser.add_argument("--coupling", type=float, default=0.2)
    args = parser.parse_args()
    if min(
        args.selector_samples,
        args.pair_samples,
        args.selector_batch_size,
    ) <= 0:
        parser.error("sampling counts must be positive")
    if min(
        args.task_alpha,
        args.task_beta,
        args.beta_inner,
        args.beta_outer,
    ) <= 0.0:
        parser.error("beta/concentration parameters must be positive")
    if args.coupling < 0.0:
        parser.error("coupling must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n_grid = parse_int_grid(args.n_tasks)
    m_grid = parse_int_grid(args.within_task_samples)
    seeds = parse_int_grid(args.seeds)
    modes = parse_modes(args.capacity_modes)
    records: list[dict[str, float | str]] = []
    for mode in modes:
        for n_tasks in n_grid:
            for within_task_samples in m_grid:
                for seed in seeds:
                    record = run_configuration(
                        n_tasks=n_tasks,
                        within_task_samples=within_task_samples,
                        seed=seed,
                        selector_samples=args.selector_samples,
                        pair_samples=args.pair_samples,
                        selector_batch_size=args.selector_batch_size,
                        task_alpha=args.task_alpha,
                        task_beta=args.task_beta,
                        beta_inner=args.beta_inner,
                        beta_outer=args.beta_outer,
                        coupling=args.coupling,
                        capacity_mode=mode,
                    )
                    records.append(record)
                    print(json.dumps(record, sort_keys=True))

    summaries = summarize_records(records)
    write_csv(args.output_dir / "results.csv", records)
    write_csv(args.output_dir / "summary.csv", summaries)
    slopes = {
        mode: fit_capacity_exponents(summaries, mode)
        for mode in modes
    }
    for mode in modes:
        plot_mode(
            args.output_dir / f"fast_rate_{mode}.png",
            summaries,
            mode,
        )

    counterexample = deterministic_overlap_counterexample(
        max(n_grid), max(m_grid)
    )
    payload = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "capacity_exponents": slopes,
        "minimum_binary_kl_validity_rate": min(
            float(row["binary_kl_valid_mean"]) for row in summaries
        ),
        "overlap_counterexample_at_largest_grid": counterexample,
        "interpretation": (
            "A_nm is estimated from the actual shared task/sample membership "
            "bits. The fixed_total mode is an explicit algorithmic scaling. "
            "Finite outputs or finite individual CMI terms alone do not imply "
            "a dataset-size-independent bound on A_nm. The deterministic "
            "revealer is an exact counterexample to the proposed overlapping-"
            "pair chain-rule inequality."
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
