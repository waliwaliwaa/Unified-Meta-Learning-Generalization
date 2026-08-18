import unittest

import torch

from meta_bounds.trajectory import (
    AlternatingBoundTracker,
    MultiStepAlternatingBoundTracker,
)


class AlternatingBoundTrackerTest(unittest.TestCase):
    def test_cumulative_estimates_are_monotone(self):
        generator = torch.Generator().manual_seed(11)
        tracker = AlternatingBoundTracker(n_tasks=20, m_query=5)
        first = tracker.add(
            step=2,
            inner_samples=torch.randn(8, 12, generator=generator),
            outer_samples=torch.randn(8, 3, generator=generator),
            inner_coefficient=0.2,
            outer_coefficient=0.1,
            step_weight=2,
        )
        second = tracker.add(
            step=4,
            inner_samples=torch.randn(8, 12, generator=generator),
            outer_samples=torch.randn(8, 3, generator=generator),
            inner_coefficient=0.2,
            outer_coefficient=0.1,
            step_weight=2,
        )

        self.assertGreaterEqual(second.covariance_bound, first.covariance_bound)
        self.assertGreaterEqual(second.trace_relaxation, first.trace_relaxation)
        self.assertGreaterEqual(
            second.gradient_second_moment_proxy,
            first.gradient_second_moment_proxy,
        )
        self.assertLessEqual(second.covariance_bound, second.trace_relaxation + 1e-10)

    def test_multi_inner_steps_are_accumulated_separately(self):
        tracker = MultiStepAlternatingBoundTracker(n_tasks=4, m_query=2)
        first = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]])
        second = torch.tensor([[1.0, 2.0], [0.0, 1.0], [2.0, 0.0]])
        estimate = tracker.add(
            step=1,
            inner_samples=[first, second],
            outer_samples=first,
            inner_coefficient=0.5,
            outer_coefficient=0.5,
        )
        expected_logdet = (
            estimate.inner[0].logdet
            + estimate.inner[1].logdet
            + estimate.outer.logdet
        )
        self.assertAlmostEqual(
            estimate.covariance_bound,
            (expected_logdet / tracker.denominator) ** 0.5,
        )


if __name__ == "__main__":
    unittest.main()
