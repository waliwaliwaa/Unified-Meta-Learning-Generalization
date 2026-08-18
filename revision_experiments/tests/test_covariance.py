import unittest

import torch

from meta_bounds.covariance import covariance_logdet


class CovarianceLogDetTest(unittest.TestCase):
    def test_matches_explicit_parameter_space_logdet(self):
        generator = torch.Generator().manual_seed(7)
        samples = torch.randn(9, 5, generator=generator, dtype=torch.float64)
        coefficient = 0.37

        estimate = covariance_logdet(samples, coefficient)
        centered = samples - samples.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / (samples.shape[0] - 1)
        sign, explicit = torch.linalg.slogdet(
            torch.eye(samples.shape[1], dtype=torch.float64)
            + coefficient * covariance
        )

        self.assertEqual(sign.item(), 1.0)
        self.assertAlmostEqual(estimate.logdet, explicit.item(), places=10)
        self.assertAlmostEqual(
            estimate.covariance_trace, torch.trace(covariance).item(), places=10
        )

    def test_constant_gradients_have_zero_covariance(self):
        samples = torch.ones(8, 100)
        estimate = covariance_logdet(samples, 123.0)
        self.assertAlmostEqual(estimate.logdet, 0.0, places=12)
        self.assertAlmostEqual(estimate.covariance_trace, 0.0, places=12)

    def test_high_dimension_uses_sample_space(self):
        samples = torch.randn(6, 50_000)
        estimate = covariance_logdet(samples, 0.01)
        self.assertEqual(estimate.dimension, 50_000)
        self.assertLessEqual(estimate.empirical_rank, 5)
        self.assertGreaterEqual(estimate.logdet, 0.0)


if __name__ == "__main__":
    unittest.main()
