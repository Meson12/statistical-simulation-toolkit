# Quantitative Finance Lab

A compact, reproducible research module for two core quant-finance tasks:

1. **Monte Carlo option pricing** under geometric Brownian motion, with antithetic variates and a Black–Scholes benchmark.
2. **Portfolio risk analytics** including historical Value at Risk (VaR), Expected Shortfall (CVaR), portfolio aggregation, and maximum drawdown.

This is an educational research implementation, not a trading system or investment recommendation.

## Requirements

Python 3.9+ and NumPy. From the repository root:

```bash
pip install numpy
```

## Example: price a European call

```python
from finance_lab.monte_carlo import price_european_option, black_scholes_price

mc = price_european_option(
    spot=100, strike=105, rate=0.04, volatility=0.20,
    time_to_maturity=1.0, option_type="call",
    n_paths=200_000, seed=7, antithetic=True,
)
benchmark = black_scholes_price(
    spot=100, strike=105, rate=0.04, volatility=0.20,
    time_to_maturity=1.0, option_type="call",
)

print(mc)
print("Black–Scholes benchmark:", benchmark)
```

The Monte Carlo result includes the estimate, standard error, and a normal-approximation 95% confidence interval. The antithetic estimator averages paired payoffs generated from (Z) and (-Z).

## Example: historical portfolio risk

```python
import numpy as np
from finance_lab.risk import portfolio_returns, historical_var, expected_shortfall, max_drawdown

asset_returns = np.array([
    [0.010, 0.004], [-0.020, -0.010], [0.005, 0.002],
    [-0.015, -0.025], [0.008, 0.006],
])
weights = np.array([0.6, 0.4])
returns = portfolio_returns(asset_returns, weights)

print("95% historical VaR:", historical_var(returns, confidence=0.95))
print("95% expected shortfall:", expected_shortfall(returns, confidence=0.95))
print("Maximum drawdown:", max_drawdown(returns))
```

Risk functions return **positive loss magnitudes** for VaR and Expected Shortfall. Returns must be simple periodic returns, not prices.

## Conventions and limitations

- Option pricing assumes constant parameters and risk-neutral geometric Brownian motion, with continuous compounding.
- The Monte Carlo confidence interval quantifies simulation error, not model risk.
- Historical VaR/Expected Shortfall depend on the selected sample and do not predict future losses.
- Maximum drawdown is calculated from a wealth index initialized at 1.
- Inputs are validated; the random seed makes simulations reproducible.

## Run tests

From the repository root:

```bash
python -m unittest discover -s finance_lab/tests -v
```
