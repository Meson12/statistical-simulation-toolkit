"""Bootstrap resampling utilities."""

import numpy as np


def bootstrap_mean_ci(data, n_resamples=5_000, confidence=0.95, seed=None):
    values = np.asarray(data, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("data must be a non-empty one-dimensional sequence")
    if n_resamples <= 0 or not 0 < confidence < 1:
        raise ValueError("Invalid resampling count or confidence level")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
