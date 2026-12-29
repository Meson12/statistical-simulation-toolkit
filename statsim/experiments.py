"""Numerical experiments illustrating statistical convergence."""

import numpy as np


def running_mean(samples):
    values = np.asarray(samples, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("samples must be a non-empty one-dimensional sequence")
    return np.cumsum(values) / np.arange(1, values.size + 1)
