from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import unittest


SCRIPT = (
    Path(__file__).parents[1]
    / "experiments"
    / "selector_meta_gibbs_rate.py"
)
SPEC = importlib.util.spec_from_file_location(
    "selector_meta_gibbs_rate", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class SelectorRateTest(unittest.TestCase):
    def test_overlap_chain_rule_counterexample(self):
        result = MODULE.deterministic_overlap_counterexample(8, 4)
        self.assertGreater(
            result["revealer_pairwise_sum_nats"],
            result["revealer_global_mi_nats"],
        )
        self.assertAlmostEqual(
            result["revealer_pairwise_to_global_ratio"],
            2.0 * 8.0 * 4.0 / (8.0 + 4.0),
        )

    def test_small_selector_run_is_finite(self):
        result = MODULE.run_configuration(
            n_tasks=4,
            within_task_samples=3,
            seed=11,
            selector_samples=4096,
            pair_samples=6,
            selector_batch_size=512,
            task_alpha=2.0,
            task_beta=2.0,
            beta_inner=4.0,
            beta_outer=4.0,
            coupling=0.2,
            capacity_mode="fixed_total",
        )
        for key in (
            "empirical_risk",
            "population_risk",
            "binary_kl_lhs",
            "pair_cmi_mean_nats",
            "aggregate_pairwise_cmi_nats",
            "normalized_rhs_nats",
        ):
            self.assertTrue(math.isfinite(float(result[key])), key)
        self.assertGreaterEqual(float(result["pair_cmi_mean_nats"]), 0.0)
        self.assertLessEqual(
            float(result["pair_cmi_mean_nats"]), math.log(4.0) + 1e-10
        )


if __name__ == "__main__":
    unittest.main()
