from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).parents[1] / "experiments" / "meta_gibbs_gaussian.py"
SPEC = importlib.util.spec_from_file_location("meta_gibbs_gaussian", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class MetaGibbsGaussianTest(unittest.TestCase):
    def test_exact_symmetrized_kl_identity(self):
        result = MODULE.gaussian_meta_gibbs(
            n_tasks=16,
            within_task_samples=5,
            task_variance=1.0,
            observation_variance=1.0,
            prior_variance=4.0,
            inverse_temperature=2.0,
            repetitions=20000,
            seed=7,
        )
        self.assertLess(result["identity_absolute_error"], 1e-12)
        self.assertLess(
            result["monte_carlo_absolute_error"],
            5.0 * result["monte_carlo_standard_error"],
        )


if __name__ == "__main__":
    unittest.main()
