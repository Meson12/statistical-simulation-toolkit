import unittest

import numpy as np

from finance_lab.monte_carlo import black_scholes_price, price_european_option
from finance_lab.risk import expected_shortfall, historical_var, max_drawdown, portfolio_returns


class OptionPricingTests(unittest.TestCase):
    def test_black_scholes_known_call_value(self):
        value = black_scholes_price(100, 100, 0.05, 0.2, 1.0, "call")
        self.assertAlmostEqual(value, 10.4506, places=3)

    def test_monte_carlo_converges_to_black_scholes(self):
        exact = black_scholes_price(100, 105, 0.04, 0.2, 1.0, "call")
        estimate = price_european_option(100, 105, 0.04, 0.2, 1.0, "call", n_paths=200_000, seed=11)
        self.assertLess(abs(estimate.price - exact), 4 * estimate.standard_error + 0.01)

    def test_seed_is_reproducible(self):
        a = price_european_option(100, 100, 0.03, 0.25, 0.5, seed=5, n_paths=10_000)
        b = price_european_option(100, 100, 0.03, 0.25, 0.5, seed=5, n_paths=10_000)
        self.assertEqual(a, b)

    def test_antithetic_requires_even_paths(self):
        with self.assertRaises(ValueError):
            price_european_option(100, 100, 0.03, 0.2, 1.0, n_paths=999)


class PortfolioRiskTests(unittest.TestCase):
    def test_portfolio_aggregation(self):
        matrix = np.array([[0.10, 0.0], [-0.10, 0.05]])
        result = portfolio_returns(matrix, np.array([0.5, 0.5]))
        np.testing.assert_allclose(result, [0.05, -0.025])

    def test_var_and_expected_shortfall(self):
        returns = np.array([0.02, 0.01, 0.0, -0.01, -0.04, -0.08])
        var = historical_var(returns, confidence=0.80)
        es = expected_shortfall(returns, confidence=0.80)
        self.assertGreaterEqual(es, var)
        self.assertGreaterEqual(var, 0.0)

    def test_max_drawdown(self):
        returns = np.array([0.10, -0.20, 0.05])
        self.assertAlmostEqual(max_drawdown(returns), 0.20, places=10)

    def test_invalid_weights_rejected(self):
        with self.assertRaises(ValueError):
            portfolio_returns(np.ones((3, 2)) * 0.01, np.array([0.2, 0.2]))


if __name__ == "__main__":
    unittest.main()
