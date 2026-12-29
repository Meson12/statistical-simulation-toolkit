import unittest
import numpy as np

from statsim.distributions import sample_normal, sample_uniform, sample_binomial, sample_poisson
from statsim.experiments import running_mean
from statsim.monte_carlo import estimate_pi, estimate_probability
from statsim.resampling import bootstrap_mean_ci


class SimulationTests(unittest.TestCase):
    def test_seed_reproducibility(self):
        np.testing.assert_array_equal(sample_normal(20, seed=7), sample_normal(20, seed=7))

    def test_distribution_shapes(self):
        self.assertEqual(sample_uniform(12, seed=1).shape, (12,))
        self.assertEqual(sample_binomial(12, seed=1).shape, (12,))
        self.assertEqual(sample_poisson(12, seed=1).shape, (12,))

    def test_pi_estimate_is_reasonable(self):
        result = estimate_pi(50_000, seed=4)
        self.assertLess(abs(result["estimate"] - np.pi), 0.03)

    def test_probability_estimate(self):
        result = estimate_probability(lambda x: x < 0, lambda rng: rng.normal(size=20_000), n=20_000, seed=3)
        self.assertAlmostEqual(result["estimate"], 0.5, delta=0.03)

    def test_running_mean(self):
        np.testing.assert_allclose(running_mean([2, 4, 6]), [2, 3, 4])

    def test_bootstrap_interval(self):
        low, high = bootstrap_mean_ci([1, 2, 3, 4, 5], n_resamples=1000, seed=1)
        self.assertLess(low, high)


if __name__ == "__main__":
    unittest.main()
