# Statistical Simulation Toolkit

A small Python toolkit for probability distributions, Monte Carlo experiments, and statistical resampling.

## Features
- Sample normal, uniform, binomial, and Poisson distributions.
- Estimate probabilities with Monte Carlo simulation and report standard error.
- Estimate pi using random points in a unit square.
- Demonstrate the law of large numbers with running sample means.
- Calculate bootstrap percentile confidence intervals.
- Plot sampled distributions and convergence using Matplotlib.
- Reproducible experiments through random seeds.

## Installation
Python 3.9 or newer is recommended.

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
```

## Quick start
Run the command-line demo:

```bash
python -m statsim
```

Or use the library:

```python
from statsim.monte_carlo import estimate_pi, estimate_probability

print(estimate_pi(n=100_000, seed=42))
result = estimate_probability(lambda x: x > 1.0, sampler=lambda rng: rng.normal(), n=50_000, seed=42)
print(result)
```

## Tests
```bash
python -m unittest discover -s tests -v
```

## Project structure
- `statsim/distributions.py`: distribution sampling helpers
- `statsim/monte_carlo.py`: Monte Carlo estimators
- `statsim/resampling.py`: bootstrap confidence intervals
- `statsim/visualization.py`: plotting helpers
- `statsim/experiments.py`: law of large numbers experiment
- `statsim/cli.py`: command-line demonstration
- `tests/`: automated tests

## License
MIT
