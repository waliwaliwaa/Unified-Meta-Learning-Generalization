from __future__ import annotations

import unittest

from meta_bounds.binary_kl import (
    binary_kl,
    midpoint_binary_kl,
    midpoint_kl_gap_bound,
    midpoint_kl_risk_interval,
)


class BinaryKLTest(unittest.TestCase):
    def test_endpoints_and_identity(self):
        self.assertEqual(binary_kl(0.0, 0.0), 0.0)
        self.assertEqual(binary_kl(1.0, 1.0), 0.0)
        self.assertEqual(midpoint_binary_kl(0.3, 0.3), 0.0)

    def test_midpoint_inverse_contains_target(self):
        empirical = 0.31
        population = 0.57
        divergence = midpoint_binary_kl(empirical, population)
        lower, upper = midpoint_kl_risk_interval(empirical, divergence)
        self.assertLessEqual(lower, population)
        self.assertGreaterEqual(upper + 1e-12, population)
        self.assertAlmostEqual(upper, population, places=10)
        self.assertGreaterEqual(
            midpoint_kl_gap_bound(empirical, divergence),
            abs(population - empirical),
        )

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            binary_kl(-0.1, 0.5)


if __name__ == "__main__":
    unittest.main()
