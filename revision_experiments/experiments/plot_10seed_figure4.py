from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "raw_gap": "#1F77B4",
    "square_bound": "#FF7F0E",
    "binary_kl_upper_gap": "#2CA02C",
    "weighted_bound": "#D62728",
    "variance_bound": "#7B4AB0",
}

METRICS = (
    ("raw_gap", "Raw gap", "o", "-"),
    ("square_bound", "Square", "D", "-"),
    ("binary_kl_upper_gap", "Binary-KL", "^", "-"),
    ("weighted_bound", "Weighted", "x", "-"),
    ("variance_bound", "Variance", "+", "--"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-seeds", type=int, default=10)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 32:
        raise RuntimeError(f"expected 32 protocol/task/query groups, found {len(rows)}")
    return rows


def asymmetric_error(row: dict[str, str], metric: str) -> tuple[float, float]:
    value = float(row[metric])
    low = float(row[f"{metric}_ci_low"])
    high = float(row[f"{metric}_ci_high"])
    return max(value - low, 0.0), max(high - value, 0.0)


def plot_protocol(
    rows: list[dict[str, str]],
    *,
    protocol: str,
    output: Path,
    expected_seeds: int,
) -> None:
    selected = [row for row in rows if row["protocol"] == protocol]
    task_counts = sorted({int(row["n_tasks"]) for row in selected})
    if len(selected) != 16 or task_counts != [16, 32, 64, 128]:
        raise RuntimeError(f"unexpected {protocol} grid")
    for row in selected:
        if int(row["n_seeds"]) != expected_seeds:
            raise RuntimeError(
                f"{protocol}, n={row['n_tasks']}, m={row['m_query_examples_per_task']} "
                f"has {row['n_seeds']} seeds"
            )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.4, 8.1),
        sharey=True,
        constrained_layout=False,
    )
    for axis, n_tasks in zip(axes.ravel(), task_counts):
        panel = sorted(
            (row for row in selected if int(row["n_tasks"]) == n_tasks),
            key=lambda row: int(row["m_query_examples_per_task"]),
        )
        x = np.asarray([float(row["m_query_examples_per_task"]) for row in panel])
        for metric, display, marker, linestyle in METRICS:
            color = COLORS[metric]
            values = np.asarray([float(row[metric]) for row in panel])
            errors = np.asarray([asymmetric_error(row, metric) for row in panel]).T
            axis.errorbar(
                x,
                values,
                yerr=errors,
                label=display,
                color=color,
                marker=marker,
                markersize=5.8,
                markeredgewidth=1.4,
                linestyle=linestyle,
                linewidth=1.9,
                elinewidth=0.9,
                ecolor=matplotlib.colors.to_rgba(color, 0.48),
                capsize=2.8,
                zorder=4 if metric in {"weighted_bound", "variance_bound"} else 3,
            )
        axis.set_xscale("log", base=2)
        axis.set_xticks(x, [str(int(value)) for value in x])
        axis.set_title(f"Task pairs n = {n_tasks}")
        axis.set_xlabel(r"$m_{te}$ query examples per task")
        axis.grid(True, which="both", alpha=0.20)

    for axis in axes[:, 0]:
        axis.set_ylabel("Raw gap / risk-scale upper estimate")

    protocol_label = (
        "fixed 1,000 outer updates (primary)"
        if protocol == "fixed_updates"
        else "fixed data passes (robustness)"
    )
    fig.suptitle(
        f"Omniglot Meta-SGLD bounds - {protocol_label}",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.915,
        f"All 16 grid points and all {expected_seeds} predeclared seeds retained; "
        "whiskers: 95% seed-bootstrap CI",
        ha="center",
        va="top",
        fontsize=9,
        color="0.30",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.08,
        top=0.79,
        wspace=0.08,
        hspace=0.28,
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.summary_csv)
    plot_protocol(
        rows,
        protocol="fixed_updates",
        output=args.output_dir / "figure4_primary_fixed_updates_10seeds.png",
        expected_seeds=args.expected_seeds,
    )
    plot_protocol(
        rows,
        protocol="fixed_passes",
        output=args.output_dir / "figure4_robustness_fixed_passes_10seeds.png",
        expected_seeds=args.expected_seeds,
    )


if __name__ == "__main__":
    main()
