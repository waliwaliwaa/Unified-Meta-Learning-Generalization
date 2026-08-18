from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


SCRIPT = (
    Path(__file__).parents[1]
    / "experiments"
    / "summarize_omniglot_matrix.py"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_omniglot_matrix", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class OmniglotMatrixSummaryTest(unittest.TestCase):
    def test_history_reader_and_summary(self):
        records = []
        for seed, value in ((1, 0.2), (2, 0.4)):
            row = {
                "label": "base",
                "shot": 1,
                "seed": seed,
                "inner_noise_var": 1e-6,
                "outer_noise_var": 1e-8,
                "history": [{"step": 1.0, "observed_gap": value}],
            }
            for metric in MODULE.FINAL_METRICS:
                row[metric] = value
            records.append(row)
        summary = MODULE.summarize(records)
        self.assertEqual(len(summary), 1)
        self.assertAlmostEqual(
            float(summary[0]["observed_gap_mean"]), 0.3
        )
        self.assertGreater(
            float(summary[0]["observed_gap_ci95"]), 0.0
        )

    def test_correlations_and_ranks(self):
        values = np.asarray([3.0, 1.0, 2.0, 2.0])
        ranks = MODULE.rankdata(values)
        np.testing.assert_allclose(ranks, [4.0, 1.0, 2.5, 2.5])
        increasing = np.asarray([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(
            MODULE.pearson_correlation(increasing, increasing), 1.0
        )
        self.assertAlmostEqual(
            MODULE.spearman_correlation(increasing, increasing), 1.0
        )

    def test_trend_and_tightness_statistics(self):
        records = []
        for shot in (1, 5):
            for seed, offset in ((1, 0.0), (2, 0.05)):
                history = []
                for step in range(1, 5):
                    gap = 0.01 * step + offset
                    history.append(
                        {
                            "step": float(step),
                            "empirical_risk": 0.8 - 0.02 * step,
                            "population_risk": 0.8 - 0.01 * step,
                            "observed_gap": gap,
                            "covariance_bound": 2.0 * gap,
                            "chen_norm_bound": 20.0 * gap,
                            "chen_incoherence_bound": 18.0 * gap,
                        }
                    )
                row = {
                    "label": "base",
                    "shot": shot,
                    "seed": seed,
                    "inner_noise_var": 1e-6,
                    "outer_noise_var": 1e-8,
                    "history": history,
                }
                for metric in MODULE.FINAL_METRICS:
                    row[metric] = history[-1].get(metric, 0.1)
                records.append(row)
        trends = MODULE.compute_trend_statistics(
            records, bootstrap_samples=100
        )
        ours = next(
            row
            for row in trends
            if row["shot"] == 1 and row["bound"] == "covariance_bound"
        )
        self.assertAlmostEqual(
            float(ours["spearman_mean_trajectory"]), 1.0
        )
        tightness = MODULE.compute_tightness_statistics(records)
        one_shot = next(row for row in tightness if row["shot"] == 1)
        self.assertAlmostEqual(
            float(one_shot["chen_incoherence_to_ours_mean"]), 9.0
        )
        self.assertEqual(
            float(one_shot["ours_validity_rate_all_checkpoints"]), 1.0
        )

    def test_noise_statistics_use_common_seeds(self):
        records = []
        labels = {
            "base": (1.0, (1, 2, 3, 4, 5)),
            "noise10x": (0.5, (1, 2, 3)),
            "noise100x": (0.25, (1, 2, 3)),
        }
        for label, (scale, seeds) in labels.items():
            for seed in seeds:
                records.append(
                    {
                        "label": label,
                        "shot": 5,
                        "seed": seed,
                        "population_accuracy": 0.4,
                        "observed_gap": 0.01 * scale,
                        "covariance_bound": 4.0 * scale,
                        "chen_incoherence_bound": 40.0 * scale,
                    }
                )
        rows = MODULE.compute_noise_sensitivity_statistics(records)
        base = next(row for row in rows if row["label"] == "base")
        hundred = next(
            row for row in rows if row["label"] == "noise100x"
        )
        self.assertEqual(int(base["n_matched_seeds"]), 3)
        self.assertEqual(str(base["matched_seeds"]), "1;2;3")
        self.assertAlmostEqual(
            float(hundred["covariance_bound_percent_change_vs_base"]),
            -75.0,
        )
        self.assertAlmostEqual(float(hundred["chen_to_ours_mean"]), 10.0)


if __name__ == "__main__":
    unittest.main()
