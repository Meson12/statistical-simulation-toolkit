"""Convenience samplers for common probability distributions."""

import numpy as np


def sample_normal(n=1, mean=0.0, std=1.0, seed=None):
    if n < 0 or std < 0:
        raise ValueError("n and std must be non-negative")
    return np.random.default_rng(seed).normal(mean, std, n)


def sample_uniform(n=1, low=0.0, high=1.0, seed=None):
    if n < 0 or high < low:
        raise ValueError("Require n >= 0 and high >= low")
    return np.random.default_rng(seed).uniform(low, high, n)


def sample_binomial(n=1, trials=1, probability=0.5, seed=None):
    if n < 0 or trials < 0 or not 0 <= probability <= 1:
        raise ValueError("Invalid binomial parameters")
    return np.random.default_rng(seed).binomial(trials, probability, n)


def sample_poisson(n=1, rate=1.0, seed=None):
    if n < 0 or rate < 0:
        raise ValueError("n and rate must be non-negative")
    return np.random.default_rng(seed).poisson(rate, n)
