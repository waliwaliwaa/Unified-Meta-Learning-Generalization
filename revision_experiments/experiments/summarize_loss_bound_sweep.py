from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from meta_bounds.loss_mi import estimate_loss_bounds


BOUND_METRICS = (
    "square_bound",
    "binary_kl_upper_gap",
    "weighted_bound",
    "variance_bound",
)
PLOT_METRICS = ("raw_gap",) + BOUND_METRICS
PLOT_LABELS = {
    "raw_gap": "Raw gap",
    "square_bound": "Square",
    "binary_kl_upper_gap": "Binary KL",
    "weighted_bound": "Weighted",
    "variance_bound": "Variance",
}
PLOT_COLORS = {
    "raw_gap": "#1f77b4",
    "square_bound": "#ff7f0e",
    "binary_kl_upper_gap": "#2ca02c",
    "weighted_bound": "#d62728",
    "variance_bound": "#9467bd",
}
PLOT_MARKERS = {
    "raw_gap": "o",
    "square_bound": "d",
    "binary_kl_upper_gap": "^",
    "weighted_bound": "x",
    "variance_bound": "+",
}


@dataclass(frozen=True)
class RunRecord:
    path: Path
    dataset: str
    protocol: str
    n_tasks: int
    query_shot: int
    m_query: int
    seed: int
    steps: int
    summary: dict[str, object]
    metadata: dict[str, object]
    samples: dict[str, np.ndarray]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_runs(input_root: Path) -> list[RunRecord]:
    records: list[RunRecord] = []
    for complete_path in sorted(input_root.glob("*/COMPLETE")):
        run_dir = complete_path.parent
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        summary_path = run_dir / "summary.json"
        samples_path = run_dir / "loss_samples.npz"
        metadata_path = run_dir / "metadata.json"
        config_path = run_dir / "config.json"
        required = (
            summary_path,
            samples_path,
            metadata_path,
            config_path,
        )
        if not all(path.exists() for path in required):
            raise RuntimeError(f"incomplete artifact set: {run_dir}")
        if _sha256(summary_path) != complete["summary_sha256"]:
            raise RuntimeError(f"summary checksum mismatch: {run_dir}")
        if _sha256(samples_path) != complete["samples_sha256"]:
            raise RuntimeError(f"samples checksum mismatch: {run_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        within_pair_overlap = int(
            metadata.get(
                "within_pair_selected_complement_class_overlap",
                metadata.get("selected_complement_class_overlap", -1),
            )
        )
        if within_pair_overlap != 0:
            raise RuntimeError(f"within-pair class leakage detected: {run_dir}")
        with np.load(samples_path) as archive:
            samples = {name: archive[name] for name in archive.files}
        lengths = {value.shape[0] for value in samples.values()}
        if len(lengths) != 1:
            raise RuntimeError(f"sample arrays have unequal lengths: {run_dir}")
        records.append(
            RunRecord(
                path=run_dir,
                dataset=str(config.get("dataset", "omniglot")),
                protocol=str(config["protocol"]),
                n_tasks=int(config["n_tasks"]),
                query_shot=int(config["query_shot"]),
                m_query=int(summary["m_query_examples_per_task"]),
                seed=int(config["seed"]),
                steps=int(config["steps"]),
                summary=summary,
                metadata=metadata,
                samples=samples,
            )
        )
    if not records:
        raise RuntimeError(f"no complete runs found under {input_root}")
    return records


def _group_key(record: RunRecord) -> tuple[str, int, int]:
    return record.protocol, record.n_tasks, record.query_shot


def group_runs(
    records: Iterable[RunRecord],
) -> dict[tuple[str, int, int], list[RunRecord]]:
    groups: dict[tuple[str, int, int], list[RunRecord]] = {}
    for record in records:
        groups.setdefault(_group_key(record), []).append(record)
    for key, runs in groups.items():
        runs.sort(key=lambda record: record.seed)
        seeds = [record.seed for record in runs]
        if len(seeds) != len(set(seeds)):
            raise RuntimeError(f"duplicate seeds for {key}")
    return groups


def pooled_estimate(
    runs: list[RunRecord],
    *,
    gamma: float,
    bias_correct_mi: bool,
    run_indices: np.ndarray | None = None,
) -> dict[str, object]:
    selected = (
        runs
        if run_indices is None
        else [runs[int(index)] for index in run_indices]
    )
    names = (
        "loss_00",
        "loss_11",
        "loss_10",
        "loss_01",
        "task_membership",
        "sample_membership",
    )
    arrays = {
        name: np.concatenate([record.samples[name] for record in selected])
        for name in names
    }
    run_ids = np.concatenate(
        [
            np.full(
                record.samples["loss_00"].shape[0],
                index,
                dtype=np.int32,
            )
            for index, record in enumerate(selected)
        ]
    )
    estimate = estimate_loss_bounds(
        loss_00=arrays["loss_00"],
        loss_11=arrays["loss_11"],
        loss_10=arrays["loss_10"],
        loss_01=arrays["loss_01"],
        task_membership=arrays["task_membership"],
        sample_membership=arrays["sample_membership"],
        run_ids=run_ids,
        gamma=gamma,
        bias_correct_mi=bias_correct_mi,
    )
    return estimate.to_dict()


def _mean_t_interval(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(values))
    if values.size < 2:
        return mean, math.nan, math.nan
    # Two-sided 95% Student-t critical values. Final runs use five seeds
    # (df=4); the wider table keeps smoke and diagnostic summaries defined
    # without adding SciPy to the isolated server environment.
    critical = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
        13: 2.160,
        14: 2.145,
        15: 2.131,
        16: 2.120,
        17: 2.110,
        18: 2.101,
        19: 2.093,
        20: 2.086,
        21: 2.080,
        22: 2.074,
        23: 2.069,
        24: 2.064,
        25: 2.060,
        26: 2.056,
        27: 2.052,
        28: 2.048,
        29: 2.045,
        30: 2.042,
    }
    degrees = values.size - 1
    t_value = critical.get(degrees, 1.96)
    sem = float(np.std(values, ddof=1) / math.sqrt(values.size))
    half = t_value * sem
    return mean, mean - half, mean + half


def summarize_groups(
    groups: dict[tuple[str, int, int], list[RunRecord]],
    *,
    gamma: float,
    bootstrap_samples: int,
    seed: int,
) -> tuple[list[dict[str, object]], dict[tuple[str, int, int], dict[str, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    bootstraps: dict[
        tuple[str, int, int], dict[str, np.ndarray]
    ] = {}
    for key in sorted(groups):
        runs = groups[key]
        # The original Figure 4 uses empirical discrete MI. Keep that raw
        # plug-in quantity as the primary curve, and record the first-order
        # bias-corrected estimate separately as a sensitivity analysis. The
        # correction is downward and can truncate a small positive MI to
        # zero, so it must not silently replace an upper-bound diagnostic.
        point = pooled_estimate(
            runs, gamma=gamma, bias_correct_mi=False
        )
        corrected_point = pooled_estimate(
            runs, gamma=gamma, bias_correct_mi=True
        )
        seed_gaps = np.array(
            [float(record.summary["observed_gap"]) for record in runs]
        )
        mean_absolute_gap, mean_absolute_low, mean_absolute_high = (
            _mean_t_interval(seed_gaps)
        )
        bootstrap_metrics = {
            metric: np.empty(bootstrap_samples, dtype=np.float64)
            for metric in PLOT_METRICS
        }
        for bootstrap_index in range(bootstrap_samples):
            indices = rng.integers(0, len(runs), size=len(runs))
            estimate = pooled_estimate(
                runs,
                gamma=gamma,
                bias_correct_mi=False,
                run_indices=indices,
            )
            bootstrap_metrics["raw_gap"][bootstrap_index] = float(
                estimate["observed_gap"]
            )
            for metric in BOUND_METRICS:
                bootstrap_metrics[metric][bootstrap_index] = float(
                    estimate[metric]
                )
        bootstraps[key] = bootstrap_metrics
        protocol, n_tasks, query_shot = key
        row: dict[str, object] = {
            "protocol": protocol,
            "n_tasks": n_tasks,
            "query_shot": query_shot,
            "m_query_examples_per_task": runs[0].m_query,
            "nm_query": n_tasks * runs[0].m_query,
            "steps": runs[0].steps,
            "n_seeds": len(runs),
            "seeds": ",".join(str(record.seed) for record in runs),
            "raw_gap": float(point["observed_gap"]),
            "raw_gap_ci_low": float(
                np.quantile(bootstrap_metrics["raw_gap"], 0.025)
            ),
            "raw_gap_ci_high": float(
                np.quantile(bootstrap_metrics["raw_gap"], 0.975)
            ),
            "mean_absolute_run_gap": mean_absolute_gap,
            "mean_absolute_run_gap_ci_low": mean_absolute_low,
            "mean_absolute_run_gap_ci_high": mean_absolute_high,
            "pooled_signed_gap": float(point["signed_gap"]),
            "pooled_empirical_risk": float(point["empirical_risk"]),
            "pooled_population_risk": float(point["population_risk"]),
            "full_loss_mi_nats": float(
                point["full_loss_mi"]["value_nats"]
            ),
            "paired_loss_mi_nats": float(
                point["paired_loss_mi"]["value_nats"]
            ),
            "single_loss_mi_nats": float(
                point["single_loss_mi"]["value_nats"]
            ),
            "fast_rate_information_nats": float(
                point["fast_rate_information_nats"]
            ),
            "gamma_variance": float(point["gamma_variance"]),
            "mi_primary_estimator": "uncorrected_discrete_plugin",
            "mi_sensitivity_estimator": (
                "support_aware_first_order_bias_corrected"
            ),
        }
        for metric in BOUND_METRICS:
            values = bootstrap_metrics[metric]
            row[metric] = float(point[metric])
            row[f"{metric}_ci_low"] = float(
                np.quantile(values, 0.025)
            )
            row[f"{metric}_ci_high"] = float(
                np.quantile(values, 0.975)
            )
            row[f"{metric}_bootstrap_consistency_rate"] = float(
                np.mean(
                    bootstrap_metrics["raw_gap"] <= values + 1e-12
                )
            )
            row[f"{metric}_point_consistent"] = int(
                float(point["observed_gap"])
                <= float(point[metric]) + 1e-12
            )
            row[f"{metric}_bias_corrected_sensitivity"] = float(
                corrected_point[metric]
            )
            row[f"{metric}_clipped"] = min(float(point[metric]), 1.0)
        rows.append(row)
    return rows, bootstraps


def _fit_rate(
    rows: list[dict[str, object]], metric: str
) -> dict[str, float]:
    x = np.array(
        [
            [
                1.0,
                math.log(float(row["n_tasks"])),
                math.log(float(row["m_query_examples_per_task"])),
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    y = np.log(
        np.maximum(
            np.array([float(row[metric]) for row in rows]),
            1e-12,
        )
    )
    coefficients, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    predicted = x @ coefficients
    residual = float(np.sum((y - predicted) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return {
        "intercept": float(coefficients[0]),
        "n_exponent": float(coefficients[1]),
        "m_exponent": float(coefficients[2]),
        "r_squared": r_squared,
    }


def rate_table(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    protocols = sorted({str(row["protocol"]) for row in rows})
    for protocol in protocols:
        subset = [
            row for row in rows if row["protocol"] == protocol
        ]
        for metric in PLOT_METRICS:
            fit = _fit_rate(subset, metric)
            output.append(
                {"protocol": protocol, "metric": metric, **fit}
            )
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_figure4(
    rows: list[dict[str, object]],
    *,
    protocol: str,
    output_path: Path,
    dataset_label: str = "Omniglot",
) -> None:
    protocol_rows = [
        row for row in rows if row["protocol"] == protocol
    ]
    n_values = sorted({int(row["n_tasks"]) for row in protocol_rows})
    if len(n_values) != 4:
        raise RuntimeError(
            f"expected four n values for {protocol}, got {n_values}"
        )
    upper_values = [
        min(
            max(float(row[f"{metric}_ci_high"]), 0.0),
            1.0,
        )
        for row in protocol_rows
        for metric in PLOT_METRICS
    ]
    shared_upper = min(max(max(upper_values) * 1.08, 0.12), 1.02)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), sharey=True)
    for axis, n_tasks in zip(axes.flat, n_values):
        subset = sorted(
            [
                row
                for row in protocol_rows
                if int(row["n_tasks"]) == n_tasks
            ],
            key=lambda row: int(row["m_query_examples_per_task"]),
        )
        x = np.array(
            [int(row["m_query_examples_per_task"]) for row in subset]
        )
        for metric in PLOT_METRICS:
            y = np.array(
                [
                    min(float(row[metric]), 1.0)
                    for row in subset
                ]
            )
            low = np.array(
                [
                    max(
                        min(
                            float(row[f"{metric}_ci_low"]),
                            1.0,
                        ),
                        0.0,
                    )
                    for row in subset
                ]
            )
            high = np.array(
                [
                    min(
                        max(
                            float(row[f"{metric}_ci_high"]),
                            0.0,
                        ),
                        1.0,
                    )
                    for row in subset
                ]
            )
            axis.plot(
                x,
                y,
                marker=PLOT_MARKERS[metric],
                color=PLOT_COLORS[metric],
                label=PLOT_LABELS[metric],
                linewidth=1.6,
                markersize=5,
            )
            axis.fill_between(
                x,
                low,
                high,
                color=PLOT_COLORS[metric],
                alpha=0.12,
                linewidth=0,
            )
        axis.set_title(f"Task pairs $n={n_tasks}$")
        axis.set_xlabel("$m_{te}$ query examples per task")
        axis.set_ylabel("Risk-scale gap / upper estimate")
        axis.set_xscale("log", base=2)
        axis.set_xticks(x)
        axis.set_xticklabels([str(value) for value in x])
        axis.set_ylim(0.0, shared_upper)
        axis.grid(alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.955),
    )
    title = (
        f"{dataset_label} Meta-SGLD meta-supersample bounds "
        f"({protocol.replace('_', ' ')})"
    )
    fig.suptitle(title, y=0.995, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_nm_rate(
    rows: list[dict[str, object]],
    output_path: Path,
    dataset_label: str = "Omniglot",
) -> None:
    protocols = sorted({str(row["protocol"]) for row in rows})
    fig, axes = plt.subplots(
        1, len(protocols), figsize=(12.0, 4.8), sharey=True
    )
    if len(protocols) == 1:
        axes = np.array([axes])
    for axis, protocol in zip(axes.flat, protocols):
        subset = [
            row for row in rows if row["protocol"] == protocol
        ]
        for metric in PLOT_METRICS:
            x = np.array([float(row["nm_query"]) for row in subset])
            y = np.array(
                [
                    max(min(float(row[metric]), 1.0), 1e-6)
                    for row in subset
                ]
            )
            axis.scatter(
                x,
                y,
                color=PLOT_COLORS[metric],
                marker=PLOT_MARKERS[metric],
                label=PLOT_LABELS[metric],
                alpha=0.8,
            )
        reference_x = np.array(
            [
                min(float(row["nm_query"]) for row in subset),
                max(float(row["nm_query"]) for row in subset),
            ]
        )
        anchor = 0.7
        axis.plot(
            reference_x,
            anchor * reference_x[0] / reference_x,
            linestyle="--",
            color="black",
            linewidth=1.0,
            label="$O((nm)^{-1})$",
        )
        axis.plot(
            reference_x,
            anchor
            * np.sqrt(reference_x[0] / reference_x),
            linestyle=":",
            color="black",
            linewidth=1.0,
            label="$O((nm)^{-1/2})$",
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("$n m_{te}$")
        axis.set_title(protocol.replace("_", " "))
        axis.grid(alpha=0.25, which="both")
    axes.flat[0].set_ylabel("Risk-scale gap / upper estimate")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
    )
    fig.suptitle(f"{dataset_label} joint query-scale diagnostic", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def validate_matrix(
    groups: dict[tuple[str, int, int], list[RunRecord]],
    *,
    expected_seeds: int,
) -> None:
    protocols = sorted({key[0] for key in groups})
    n_values = sorted({key[1] for key in groups})
    q_values = sorted({key[2] for key in groups})
    expected_keys = {
        (protocol, n_tasks, query_shot)
        for protocol in protocols
        for n_tasks in n_values
        for query_shot in q_values
    }
    if set(groups) != expected_keys:
        missing = sorted(expected_keys - set(groups))
        extra = sorted(set(groups) - expected_keys)
        raise RuntimeError(f"matrix mismatch; missing={missing}, extra={extra}")
    for key, runs in groups.items():
        if len(runs) != expected_seeds:
            raise RuntimeError(
                f"{key} has {len(runs)} seeds, expected {expected_seeds}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-seeds", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    parser.add_argument("--gamma", type=float, default=0.9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_runs(args.input_root)
    datasets = sorted({record.dataset for record in records})
    if len(datasets) != 1:
        raise RuntimeError(f"mixed datasets in one matrix: {datasets}")
    dataset = datasets[0]
    dataset_label = "FC100" if dataset == "fc100" else "Omniglot"
    groups = group_runs(records)
    validate_matrix(groups, expected_seeds=args.expected_seeds)
    rows, _ = summarize_groups(
        groups,
        gamma=args.gamma,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
    )
    rates = rate_table(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "final_summary.csv", rows)
    write_csv(args.output_dir / "rate_exponents.csv", rates)
    for protocol in sorted({str(row["protocol"]) for row in rows}):
        plot_figure4(
            rows,
            protocol=protocol,
            output_path=args.output_dir
            / f"figure4_meta_sgld_{protocol}.png",
            dataset_label=dataset_label,
        )
    plot_nm_rate(
        rows,
        args.output_dir / "nm_rate_diagnostic.png",
        dataset_label=dataset_label,
    )
    payload = {
        "input_root": str(args.input_root),
        "dataset": dataset,
        "run_count": len(records),
        "group_count": len(groups),
        "expected_seeds": args.expected_seeds,
        "bootstrap_samples": args.bootstrap_samples,
        "gamma": args.gamma,
        "rows": rows,
        "rate_exponents": rates,
        "reporting_note": (
            "Primary loss-MI curves use unconditional exchangeable pooled "
            "uncorrected discrete plug-in estimates, matching the empirical "
            "construction of the source Figure 4. First-order bias-corrected "
            "values are retained as sensitivity columns because the "
            "downward correction can truncate weak MI to zero. Raw gap is "
            "the absolute pooled signed gap across matched seeds; the mean "
            "absolute single-run realization gap is a separate diagnostic. "
            "Bootstrap consistency is descriptive, not a finite-sample "
            "proof of bound validity. Curves are clipped at the trivial "
            "risk-scale upper limit one only in figures; CSV files retain "
            "raw values."
        ),
    }
    (args.output_dir / "matrix_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "COMPLETE").write_text(
        json.dumps(
            {
                "final_summary_sha256": _sha256(
                    args.output_dir / "final_summary.csv"
                ),
                "matrix_summary_sha256": _sha256(
                    args.output_dir / "matrix_summary.json"
                ),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "run_count": len(records),
                "group_count": len(groups),
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
