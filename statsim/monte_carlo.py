"""Monte Carlo estimators."""

import numpy as np


def estimate_probability(event, sampler, n=10_000, seed=None):
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    samples = np.asarray(sampler(rng))
    if samples.size != n:
        raise ValueError("sampler must return exactly n samples")
    outcomes = np.asarray(event(samples), dtype=float)
    if outcomes.shape != samples.shape:
        raise ValueError("event must return one boolean per sample")
    p = float(np.mean(outcomes))
    standard_error = float(np.sqrt(p * (1.0 - p) / n))
    return {"estimate": p, "standard_error": standard_error, "trials": n}


def estimate_pi(n=100_000, seed=None):
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1.0, 1.0, size=(n, 2))
    inside = np.sum(np.sum(points**2, axis=1) <= 1.0)
    p = inside / n
    estimate = 4.0 * p
    standard_error = 4.0 * np.sqrt(p * (1.0 - p) / n)
    return {"estimate": float(estimate), "standard_error": float(standard_error), "trials": n}
