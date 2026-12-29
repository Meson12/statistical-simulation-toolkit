"""Plotting helpers for simulation output."""

import matplotlib.pyplot as plt
import numpy as np


def plot_histogram(samples, title="Sample distribution", bins=30):
    fig, ax = plt.subplots()
    ax.hist(np.asarray(samples), bins=bins, density=True, alpha=0.75)
    ax.set(title=title, xlabel="Value", ylabel="Density")
    fig.tight_layout()
    return fig, ax


def plot_running_mean(values, title="Convergence of running mean"):
    data = np.asarray(values, dtype=float)
    fig, ax = plt.subplots()
    ax.plot(np.arange(1, data.size + 1), data)
    ax.set(title=title, xlabel="Number of samples", ylabel="Running mean")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax
