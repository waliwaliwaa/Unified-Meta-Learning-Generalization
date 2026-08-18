from __future__ import annotations

import math
import unittest

import numpy as np

from meta_bounds.loss_mi import (
    discrete_mutual_information,
    estimate_loss_bounds,
)


class DiscreteMutualInformationTest(unittest.TestCase):
    def test_independent_balanced_channel_is_zero(self):
        x = np.tile(np.array([0, 0, 1, 1]), 200)
        y = np.tile(np.array([0, 1, 0, 1]), 200)
        estimate = discrete_mutual_information(x, y)
        self.assertAlmostEqual(estimate.value_nats, 0.0, places=12)

    def test_perfect_balanced_channel_is_log_two(self):
        x = np.tile(np.array([0, 1]), 1000)
        estimate = discrete_mutual_information(x, x)
        self.assertAlmostEqual(
            estimate.empirical_value_nats, math.log(2.0), places=12
        )
        self.assertGreater(estimate.value_nats, 0.69)


class LossBoundEstimateTest(unittest.TestCase):
    def test_shapes_and_ranges(self):
        repeats = 400
        task = np.tile(np.array([0, 0, 1, 1]), repeats)
        sample = np.tile(np.array([0, 1, 0, 1]), repeats)
        run_ids = np.repeat(np.arange(8), task.size // 8)
        loss_00 = sample.copy()
        loss_11 = 1 - sample
        loss_10 = np.bitwise_xor(task, sample)
        loss_01 = 1 - loss_10
        estimate = estimate_loss_bounds(
            loss_00=loss_00,
            loss_11=loss_11,
            loss_10=loss_10,
            loss_01=loss_01,
            task_membership=task,
            sample_membership=sample,
            run_ids=run_ids,
        )
        payload = estimate.to_dict()
        for name in (
            "empirical_risk",
            "population_risk",
            "observed_gap",
            "square_bound",
            "binary_kl_upper_gap",
            "weighted_bound",
            "variance_bound",
        ):
            self.assertTrue(math.isfinite(float(payload[name])))
            self.assertGreaterEqual(float(payload[name]), 0.0)
        self.assertLessEqual(estimate.empirical_risk, 1.0)
        self.assertLessEqual(estimate.population_risk, 1.0)

    def test_zero_fast_information_never_produces_negative_bound(self):
        task = np.tile(np.array([0, 0, 1, 1]), 400)
        sample = np.tile(np.array([0, 1, 0, 1]), 400)
        run_ids = np.repeat(np.arange(8), task.size // 8)
        zeros = np.zeros_like(task)
        estimate = estimate_loss_bounds(
            loss_00=zeros,
            loss_11=zeros,
            loss_10=zeros,
            loss_01=zeros,
            task_membership=task,
            sample_membership=sample,
            run_ids=run_ids,
        )
        self.assertGreaterEqual(estimate.weighted_bound, 0.0)
        self.assertGreaterEqual(estimate.variance_bound, 0.0)
        self.assertAlmostEqual(estimate.weighted_bound, 0.0, places=7)
        self.assertAlmostEqual(estimate.variance_bound, 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
