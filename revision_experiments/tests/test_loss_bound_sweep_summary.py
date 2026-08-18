from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


EXPERIMENTS = Path(__file__).parents[1] / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
SCRIPT = EXPERIMENTS / "summarize_loss_bound_sweep.py"
SPEC = importlib.util.spec_from_file_location(
    "summarize_loss_bound_sweep", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class LossBoundSweepSummaryTest(unittest.TestCase):
    def test_rate_fit_recovers_separable_power_law(self):
        rows = []
        for n_tasks in (16, 32, 64, 128):
            for m_query in (5, 10, 20, 40):
                rows.append(
                    {
                        "n_tasks": n_tasks,
                        "m_query_examples_per_task": m_query,
                        "raw_gap": 3.0
                        * n_tasks ** (-0.5)
                        * m_query ** (-1.0),
                    }
                )
        fit = MODULE._fit_rate(rows, "raw_gap")
        self.assertAlmostEqual(fit["n_exponent"], -0.5, places=10)
        self.assertAlmostEqual(fit["m_exponent"], -1.0, places=10)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=10)

    def test_summary_uses_absolute_pooled_signed_gap(self):
        records = []
        for seed, loss_00, loss_11 in (
            (2026, 0, 1),
            (2027, 1, 0),
        ):
            samples = {
                "loss_00": np.full(8, loss_00, dtype=np.uint8),
                "loss_11": np.full(8, loss_11, dtype=np.uint8),
                "loss_10": np.zeros(8, dtype=np.uint8),
                "loss_01": np.zeros(8, dtype=np.uint8),
                "task_membership": np.zeros(8, dtype=np.uint8),
                "sample_membership": np.zeros(8, dtype=np.uint8),
            }
            records.append(
                MODULE.RunRecord(
                    path=Path(f"seed-{seed}"),
                    dataset="omniglot",
                    protocol="fixed_updates",
                    n_tasks=1,
                    query_shot=1,
                    m_query=1,
                    seed=seed,
                    steps=1,
                    summary={"observed_gap": 1.0},
                    metadata={},
                    samples=samples,
                )
            )
        groups = {("fixed_updates", 1, 1): records}
        rows, _ = MODULE.summarize_groups(
            groups,
            gamma=0.9,
            bootstrap_samples=32,
            seed=123,
        )
        row = rows[0]
        self.assertAlmostEqual(float(row["raw_gap"]), 0.0)
        self.assertAlmostEqual(float(row["mean_absolute_run_gap"]), 1.0)
        self.assertIn(
            "weighted_bound_bias_corrected_sensitivity", row
        )
        self.assertIn(
            "weighted_bound_bootstrap_consistency_rate", row
        )


if __name__ == "__main__":
    unittest.main()
