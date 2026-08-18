from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FINAL_METRICS = (
    "empirical_accuracy",
    "population_accuracy",
    "empirical_risk",
    "population_risk",
    "observed_gap",
    "covariance_bound",
    "chen_norm_bound",
    "chen_incoherence_bound",
    "two_step_cmi_proxy",
)

HISTORY_METRICS = (
    "empirical_risk",
    "population_risk",
    "observed_gap",
    "covariance_bound",
    "chen_norm_bound",
    "chen_incoherence_bound",
)

BOUND_METRICS = (
    "covariance_bound",
    "chen_norm_bound",
    "chen_incoherence_bound",
)

NOISE_LABELS = ("base", "noise10x", "noise100x")
NOISE_MULTIPLIERS = {
    "base": 1.0,
    "noise10x": 10.0,
    "noise100x": 100.0,
}


def read_history(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]


def discover_runs(root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for config_path in sorted(root.glob("*/config.json")):
        run_dir = config_path.parent
        summary_path = run_dir / "summary.json"
        history_path = run_dir / "history.csv"
        if not summary_path.is_file() or not history_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        record: dict[str, object] = {
            "run_dir": str(run_dir),
            "dataset": str(config.get("dataset", "omniglot")),
            "label": run_dir.name.split("-")[0],
            "shot": int(config["shot"]),
            "seed": int(config["seed"]),
            "inner_noise_var": float(config["inner_noise_var"]),
            "outer_noise_var": float(config["outer_noise_var"]),
            "history": read_history(history_path),
        }
        for metric in FINAL_METRICS:
            record[metric] = float(summary[metric])
        records.append(record)
    if not records:
        raise RuntimeError(f"no complete runs found under {root}")
    return records


def summarize(
    records: list[dict[str, object]],
) -> list[dict[str, float | str]]:
    keys = sorted(
        {(str(row["label"]), int(row["shot"])) for row in records}
    )
    output: list[dict[str, float | str]] = []
    for label, shot in keys:
        rows = [
            row
            for row in records
            if row["label"] == label and int(row["shot"]) == shot
        ]
        result: dict[str, float | str] = {
            "label": label,
            "shot": float(shot),
            "n_seeds": float(len(rows)),
            "inner_noise_var": float(rows[0]["inner_noise_var"]),
            "outer_noise_var": float(rows[0]["outer_noise_var"]),
        }
        for metric in FINAL_METRICS:
            values = np.asarray(
                [float(row[metric]) for row in rows], dtype=np.float64
            )
            result[f"{metric}_mean"] = float(values.mean())
            result[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
            result[f"{metric}_ci95"] = (
                1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
                if len(values) > 1
                else 0.0
            )
        output.append(result)
    return output


def write_csv(
    path: Path, rows: list[dict[str, float | str | int]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_records(
    records: Iterable[dict[str, object]],
    *,
    label: str,
    shot: int,
) -> list[dict[str, object]]:
    return sorted(
        (
            row
            for row in records
            if row["label"] == label and int(row["shot"]) == shot
        ),
        key=lambda row: int(row["seed"]),
    )


def history_matrices(
    records: list[dict[str, object]],
    shot: int,
    *,
    label: str = "base",
) -> dict[str, np.ndarray]:
    rows = select_records(records, label=label, shot=shot)
    if not rows:
        raise RuntimeError(f"missing {label} runs for {shot}-shot")
    first_history = rows[0]["history"]
    assert isinstance(first_history, list)
    steps = np.asarray(
        [entry["step"] for entry in first_history], dtype=np.float64
    )
    result = {"step": steps}
    for metric in HISTORY_METRICS:
        matrix = np.asarray(
            [
                [entry[metric] for entry in row["history"]]
                for row in rows
            ],
            dtype=np.float64,
        )
        if matrix.shape[1] != len(steps):
            raise RuntimeError(
                f"inconsistent checkpoint count for {label}, {shot}-shot"
            )
        result[metric] = matrix
    return result


def arithmetic_summary(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = matrix.mean(axis=0)
    if matrix.shape[0] > 1:
        ci95 = 1.96 * matrix.std(axis=0, ddof=1) / math.sqrt(matrix.shape[0])
    else:
        ci95 = np.zeros_like(mean)
    return mean, ci95


def geometric_summary(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    log_values = np.log(np.maximum(matrix, 1e-12))
    mean_log = log_values.mean(axis=0)
    if matrix.shape[0] > 1:
        ci_log = (
            1.96
            * log_values.std(axis=0, ddof=1)
            / math.sqrt(matrix.shape[0])
        )
    else:
        ci_log = np.zeros_like(mean_log)
    return (
        np.exp(mean_log),
        np.exp(mean_log - ci_log),
        np.exp(mean_log + ci_log),
    )


def normalize_to_group_baseline(matrix: np.ndarray) -> np.ndarray:
    denominator = np.maximum(matrix.mean(axis=0)[0], 1e-12)
    return matrix / denominator


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while (
            end < len(values)
            and values[order[end]] == values[order[start]]
        ):
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = math.sqrt(
        float(np.dot(x_centered, x_centered))
        * float(np.dot(y_centered, y_centered))
    )
    if denominator == 0.0:
        return 0.0
    return float(np.dot(x_centered, y_centered) / denominator)


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_correlation(rankdata(x), rankdata(y))


def _percentile_interval(values: np.ndarray) -> tuple[float, float]:
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def compute_trend_statistics(
    records: list[dict[str, object]],
    *,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 20260730,
) -> list[dict[str, float | str | int]]:
    output: list[dict[str, float | str | int]] = []
    for shot in (1, 5):
        matrices = history_matrices(records, shot)
        gap = matrices["observed_gap"]
        rng = np.random.default_rng(bootstrap_seed + shot)
        indices = rng.integers(
            0, gap.shape[0], size=(bootstrap_samples, gap.shape[0])
        )
        for metric in BOUND_METRICS:
            bound = matrices[metric]
            mean_gap = gap.mean(axis=0)
            mean_bound = bound.mean(axis=0)
            point_pearson = pearson_correlation(mean_gap, mean_bound)
            point_spearman = spearman_correlation(mean_gap, mean_bound)
            bootstrap_pearson = np.empty(bootstrap_samples)
            bootstrap_spearman = np.empty(bootstrap_samples)
            for index, sampled_rows in enumerate(indices):
                sampled_gap = gap[sampled_rows].mean(axis=0)
                sampled_bound = bound[sampled_rows].mean(axis=0)
                bootstrap_pearson[index] = pearson_correlation(
                    sampled_gap, sampled_bound
                )
                bootstrap_spearman[index] = spearman_correlation(
                    sampled_gap, sampled_bound
                )
            per_seed_pearson = np.asarray(
                [
                    pearson_correlation(gap[index], bound[index])
                    for index in range(gap.shape[0])
                ]
            )
            per_seed_spearman = np.asarray(
                [
                    spearman_correlation(gap[index], bound[index])
                    for index in range(gap.shape[0])
                ]
            )
            pearson_low, pearson_high = _percentile_interval(
                bootstrap_pearson
            )
            spearman_low, spearman_high = _percentile_interval(
                bootstrap_spearman
            )
            output.append(
                {
                    "shot": shot,
                    "bound": metric,
                    "n_seeds": gap.shape[0],
                    "n_checkpoints": gap.shape[1],
                    "pearson_mean_trajectory": point_pearson,
                    "pearson_seed_bootstrap_ci95_low": pearson_low,
                    "pearson_seed_bootstrap_ci95_high": pearson_high,
                    "spearman_mean_trajectory": point_spearman,
                    "spearman_seed_bootstrap_ci95_low": spearman_low,
                    "spearman_seed_bootstrap_ci95_high": spearman_high,
                    "per_seed_pearson_mean": float(
                        per_seed_pearson.mean()
                    ),
                    "per_seed_pearson_std": float(
                        per_seed_pearson.std(ddof=1)
                    ),
                    "per_seed_spearman_mean": float(
                        per_seed_spearman.mean()
                    ),
                    "per_seed_spearman_std": float(
                        per_seed_spearman.std(ddof=1)
                    ),
                }
            )
    return output


def _scalar_mean_ci95(values: np.ndarray) -> tuple[float, float]:
    mean = float(values.mean())
    ci95 = (
        1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
        if len(values) > 1
        else 0.0
    )
    return mean, ci95


def compute_tightness_statistics(
    records: list[dict[str, object]],
) -> list[dict[str, float | int]]:
    output: list[dict[str, float | int]] = []
    for shot in (1, 5):
        matrices = history_matrices(records, shot)
        gap = np.maximum(matrices["observed_gap"][:, -1], 1e-12)
        ours = matrices["covariance_bound"][:, -1]
        chen_norm = matrices["chen_norm_bound"][:, -1]
        chen_incoherence = matrices["chen_incoherence_bound"][:, -1]
        ours_to_gap, ours_to_gap_ci = _scalar_mean_ci95(ours / gap)
        norm_to_gap, norm_to_gap_ci = _scalar_mean_ci95(chen_norm / gap)
        incoherence_to_gap, incoherence_to_gap_ci = _scalar_mean_ci95(
            chen_incoherence / gap
        )
        norm_to_ours, norm_to_ours_ci = _scalar_mean_ci95(
            chen_norm / ours
        )
        incoherence_to_ours, incoherence_to_ours_ci = _scalar_mean_ci95(
            chen_incoherence / ours
        )
        output.append(
            {
                "shot": shot,
                "n_seeds": len(gap),
                "ours_to_gap_mean": ours_to_gap,
                "ours_to_gap_ci95": ours_to_gap_ci,
                "chen_norm_to_gap_mean": norm_to_gap,
                "chen_norm_to_gap_ci95": norm_to_gap_ci,
                "chen_incoherence_to_gap_mean": incoherence_to_gap,
                "chen_incoherence_to_gap_ci95": incoherence_to_gap_ci,
                "chen_norm_to_ours_mean": norm_to_ours,
                "chen_norm_to_ours_ci95": norm_to_ours_ci,
                "chen_incoherence_to_ours_mean": incoherence_to_ours,
                "chen_incoherence_to_ours_ci95": (
                    incoherence_to_ours_ci
                ),
                "ours_validity_rate_all_checkpoints": float(
                    np.mean(
                        matrices["covariance_bound"]
                        >= matrices["observed_gap"]
                    )
                ),
                "chen_norm_validity_rate_all_checkpoints": float(
                    np.mean(
                        matrices["chen_norm_bound"]
                        >= matrices["observed_gap"]
                    )
                ),
                "chen_incoherence_validity_rate_all_checkpoints": float(
                    np.mean(
                        matrices["chen_incoherence_bound"]
                        >= matrices["observed_gap"]
                    )
                ),
            }
        )
    return output


def compute_noise_sensitivity_statistics(
    records: list[dict[str, object]],
) -> list[dict[str, float | str | int]]:
    grouped = {
        label: select_records(records, label=label, shot=5)
        for label in NOISE_LABELS
    }
    missing = [label for label, rows in grouped.items() if not rows]
    if missing:
        raise RuntimeError(f"missing 5-shot noise runs: {missing}")
    common_seeds = set.intersection(
        *(
            {int(row["seed"]) for row in grouped[label]}
            for label in NOISE_LABELS
        )
    )
    if not common_seeds:
        raise RuntimeError("noise configurations have no common 5-shot seeds")

    output: list[dict[str, float | str | int]] = []
    for label in NOISE_LABELS:
        rows = [
            row
            for row in grouped[label]
            if int(row["seed"]) in common_seeds
        ]
        result: dict[str, float | str | int] = {
            "label": label,
            "shot": 5,
            "noise_variance_multiplier": NOISE_MULTIPLIERS[label],
            "n_matched_seeds": len(rows),
            "matched_seeds": ";".join(
                str(seed) for seed in sorted(common_seeds)
            ),
        }
        for metric in (
            "population_accuracy",
            "observed_gap",
            "covariance_bound",
            "chen_incoherence_bound",
        ):
            values = np.asarray(
                [float(row[metric]) for row in rows], dtype=np.float64
            )
            mean, ci95 = _scalar_mean_ci95(values)
            result[f"{metric}_mean"] = mean
            result[f"{metric}_ci95"] = ci95
        chen_to_ours = np.asarray(
            [
                float(row["chen_incoherence_bound"])
                / float(row["covariance_bound"])
                for row in rows
            ],
            dtype=np.float64,
        )
        ratio_mean, ratio_ci95 = _scalar_mean_ci95(chen_to_ours)
        result["chen_to_ours_mean"] = ratio_mean
        result["chen_to_ours_ci95"] = ratio_ci95
        output.append(result)

    base = next(row for row in output if row["label"] == "base")
    for row in output:
        row["held_out_accuracy_delta_percentage_points_vs_base"] = (
            float(row["population_accuracy_mean"])
            - float(base["population_accuracy_mean"])
        ) * 100.0
        for metric in (
            "observed_gap",
            "covariance_bound",
            "chen_incoherence_bound",
        ):
            row[f"{metric}_percent_change_vs_base"] = 100.0 * (
                float(row[f"{metric}_mean"])
                / float(base[f"{metric}_mean"])
                - 1.0
            )
    return output


def _plot_mean_ci(
    axis: plt.Axes,
    x: np.ndarray,
    matrix: np.ndarray,
    *,
    label: str,
    color: str,
    linestyle: str = "-",
    marker: str | None = None,
    alpha: float = 0.12,
) -> None:
    mean, ci95 = arithmetic_summary(matrix)
    axis.plot(
        x,
        mean,
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        linewidth=1.8,
        markersize=4,
    )
    axis.fill_between(
        x,
        np.maximum(mean - ci95, 0.0),
        mean + ci95,
        color=color,
        alpha=alpha,
        linewidth=0,
    )


def plot_main_figure(
    png_path: Path,
    pdf_path: Path,
    records: list[dict[str, object]],
    noise_rows: list[dict[str, float | str | int]],
    trend_rows: list[dict[str, float | str | int]],
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.7))
    shot_colors = {1: "tab:blue", 5: "tab:orange"}
    metric_colors = {
        "observed_gap": "black",
        "covariance_bound": "#0072B2",
        "chen_incoherence_bound": "#D55E00",
    }

    # (a) Learning dynamics: risk is the theoretical quantity; accuracy is
    # deliberately left to the noise panel as a performance diagnostic.
    axis = axes[0, 0]
    for shot in (1, 5):
        matrices = history_matrices(records, shot)
        steps = matrices["step"]
        _plot_mean_ci(
            axis,
            steps,
            matrices["empirical_risk"],
            label=f"{shot}-shot empirical",
            color=shot_colors[shot],
            linestyle="-",
        )
        _plot_mean_ci(
            axis,
            steps,
            matrices["population_risk"],
            label=f"{shot}-shot held-out",
            color=shot_colors[shot],
            linestyle="--",
        )
    axis.set(
        title="(a) Meta-SGLD learning dynamics",
        xlabel="Outer update",
        ylabel="Bounded risk",
    )
    axis.grid(True, alpha=0.22)
    axis.legend(ncol=2)

    # (b) Use a common five-seed step-100 mean as denominator. Dividing each
    # seed by its own sometimes-near-zero initial gap creates unstable ratios.
    # This panel is only for shape/trend; absolute values remain in the tables.
    axis = axes[0, 1]
    for shot, linestyle in ((1, "-"), (5, "--")):
        matrices = history_matrices(records, shot)
        steps = matrices["step"]
        for metric, display in (
            ("observed_gap", "Raw gap"),
            ("covariance_bound", "Ours"),
            ("chen_incoherence_bound", "Chen"),
        ):
            normalized = normalize_to_group_baseline(matrices[metric])
            _plot_mean_ci(
                axis,
                steps,
                normalized,
                label=f"{display}, {shot}-shot",
                color=metric_colors[metric],
                linestyle=linestyle,
                alpha=0.08,
            )
    trend_lookup = {
        (int(row["shot"]), str(row["bound"])): row
        for row in trend_rows
    }
    annotation = "\n".join(
        (
            (
                f"{shot}-shot $r_s$: ours "
                f"{float(trend_lookup[(shot, 'covariance_bound')]['spearman_mean_trajectory']):.2f}, "
                f"Chen "
                f"{float(trend_lookup[(shot, 'chen_incoherence_bound')]['spearman_mean_trajectory']):.2f}"
            )
            for shot in (1, 5)
        )
    )
    axis.text(
        0.03,
        0.96,
        annotation,
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
    )
    axis.set(
        title="(b) Trend consistency (group-baseline normalized)",
        xlabel="Outer update",
        ylabel="Relative value (step 100 = 1)",
    )
    axis.grid(True, alpha=0.22)
    axis.legend(ncol=2)

    # (c) Directly compare the tighter Chen relaxation with ours. This avoids
    # unstable division by a raw gap that can be very close to zero; bound/gap
    # values and validity rates remain available in the exported statistics.
    axis = axes[1, 0]
    for shot, linestyle in ((1, "-"), (5, "--")):
        matrices = history_matrices(records, shot)
        steps = matrices["step"]
        ratio = (
            matrices["chen_incoherence_bound"]
            / matrices["covariance_bound"]
        )
        center, lower, upper = geometric_summary(ratio)
        axis.plot(
            steps,
            center,
            label=f"{shot}-shot",
            color=shot_colors[shot],
            linestyle=linestyle,
            linewidth=1.8,
        )
        axis.fill_between(
            steps,
            lower,
            upper,
            color=shot_colors[shot],
            alpha=0.12,
            linewidth=0,
        )
    axis.axhline(1.0, color="0.35", linestyle=":", linewidth=1.2)
    axis.set(
        title="(c) Tightness improvement over Chen",
        xlabel="Outer update",
        ylabel="Chen bound / ours (geometric mean)",
    )
    axis.grid(True, alpha=0.22)
    axis.legend()

    # (d) Only 5-shot is retained for the compact sensitivity study.
    axis = axes[1, 1]
    noise_lookup = {
        str(row["label"]): row for row in noise_rows
    }
    missing = [
        label for label in NOISE_LABELS if label not in noise_lookup
    ]
    if missing:
        raise RuntimeError(f"missing 5-shot noise summaries: {missing}")
    multipliers = np.asarray(
        [NOISE_MULTIPLIERS[label] for label in NOISE_LABELS]
    )
    accuracy = np.asarray(
        [
            float(noise_lookup[label]["population_accuracy_mean"])
            for label in NOISE_LABELS
        ]
    )
    accuracy_ci = np.asarray(
        [
            float(noise_lookup[label]["population_accuracy_ci95"])
            for label in NOISE_LABELS
        ]
    )
    accuracy_line = axis.errorbar(
        multipliers,
        accuracy,
        yerr=accuracy_ci,
        label="Held-out accuracy",
        color="#009E73",
        marker="o",
        capsize=3,
        linewidth=1.8,
    )
    axis.set_xscale("log")
    axis.set(
        title="(d) 5-shot SGLD noise sensitivity",
        xlabel="Noise variance multiplier",
        ylabel="Held-out accuracy",
    )
    axis.set_xticks(multipliers, ["1×", "10×", "100×"])
    axis.grid(True, which="both", alpha=0.22)

    right_axis = axis.twinx()
    noise_artists = []
    for metric, display, color, marker in (
        ("observed_gap", "Raw gap", "black", "D"),
        ("covariance_bound", "Ours", metric_colors["covariance_bound"], "s"),
        (
            "chen_incoherence_bound",
            "Chen",
            metric_colors["chen_incoherence_bound"],
            "^",
        ),
    ):
        values = np.asarray(
            [
                float(noise_lookup[label][f"{metric}_mean"])
                for label in NOISE_LABELS
            ]
        )
        ci95 = np.asarray(
            [
                float(noise_lookup[label][f"{metric}_ci95"])
                for label in NOISE_LABELS
            ]
        )
        artist = right_axis.errorbar(
            multipliers,
            values,
            yerr=np.minimum(ci95, values * 0.95),
            label=display,
            color=color,
            marker=marker,
            linestyle="--",
            capsize=3,
            linewidth=1.5,
        )
        noise_artists.append(artist)
    right_axis.set_yscale("log")
    right_axis.set_ylabel("Final gap or bound (log scale)")
    artists = [accuracy_line, *noise_artists]
    labels = [artist.get_label() for artist in artists]
    axis.legend(artists, labels, loc="best")

    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = discover_runs(args.input_root)
    datasets = sorted({str(row["dataset"]) for row in records})
    if len(datasets) != 1:
        raise RuntimeError(f"mixed datasets in one matrix: {datasets}")
    summaries = summarize(records)
    trend_rows = compute_trend_statistics(
        records, bootstrap_samples=args.bootstrap_samples
    )
    tightness_rows = compute_tightness_statistics(records)
    noise_rows = compute_noise_sensitivity_statistics(records)
    write_csv(args.output_dir / "final_summary.csv", summaries)
    write_csv(args.output_dir / "trend_statistics.csv", trend_rows)
    write_csv(args.output_dir / "tightness_statistics.csv", tightness_rows)
    write_csv(
        args.output_dir / "noise_sensitivity_statistics.csv", noise_rows
    )
    plot_main_figure(
        args.output_dir / "main_sgld_results.png",
        args.output_dir / "main_sgld_results.pdf",
        records,
        noise_rows,
        trend_rows,
    )

    seed_counts = {
        f"{label}_{shot}shot": sum(
            row["label"] == label and int(row["shot"]) == shot
            for row in records
        )
        for label in NOISE_LABELS
        for shot in (1, 5)
    }
    payload = {
        "complete_runs": len(records),
        "dataset": datasets[0],
        "seed_counts": seed_counts,
        "trend_statistics": trend_rows,
        "tightness_statistics": tightness_rows,
        "noise_sensitivity_statistics": noise_rows,
        "note": (
            "Main dynamics use five independent base-noise seeds. The compact "
            "noise study uses the matched 5-shot seeds 2026-2028 at each of "
            "1x, 10x, and 100x noise variance. Chen incoherence is the tighter "
            "Chen curve in the figure; both Chen variants are exported in "
            "final_summary.csv."
        ),
    }
    (args.output_dir / "matrix_summary.json").write_text(
        json.dumps(
            payload, indent=2, sort_keys=True, allow_nan=False
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
