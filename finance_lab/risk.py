"""Historical portfolio risk metrics using simple periodic returns."""

import numpy as np


def _returns_array(returns: np.ndarray) -> np.ndarray:
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("returns must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("returns must contain only finite values")
    if np.any(values < -1.0):
        raise ValueError("simple returns cannot be below -100%")
    return values


def portfolio_returns(asset_returns: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Aggregate an (observations x assets) return matrix using fixed weights.

    Weights may be long-only or include short positions, but must sum to one.
    This is a single-period weighted-return approximation; it does not rebalance
    weights through time or model transaction costs.
    """
    matrix = np.asarray(asset_returns, dtype=float)
    allocation = np.asarray(weights, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("asset_returns must be a non-empty 2D matrix")
    if allocation.ndim != 1 or allocation.size != matrix.shape[1]:
        raise ValueError("weights must have one entry per asset")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(allocation)):
        raise ValueError("inputs must contain only finite values")
    if np.any(matrix < -1.0):
        raise ValueError("simple returns cannot be below -100%")
    if not np.isclose(np.sum(allocation), 1.0):
        raise ValueError("weights must sum to 1")
    return matrix @ allocation


def historical_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical VaR as a positive loss magnitude at the requested confidence."""
    values = _returns_array(returns)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return float(max(0.0, -np.quantile(values, 1.0 - confidence)))


def expected_shortfall(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical Expected Shortfall: mean loss in the lower return tail."""
    values = _returns_array(returns)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    cutoff = np.quantile(values, 1.0 - confidence)
    tail = values[values <= cutoff]
    return float(max(0.0, -np.mean(tail)))


def max_drawdown(returns: np.ndarray) -> float:
    """Largest peak-to-trough decline in a wealth index initialized at 1."""
    values = _returns_array(returns)
    wealth = np.cumprod(1.0 + values)
    wealth = np.concatenate(([1.0], wealth))
    peaks = np.maximum.accumulate(wealth)
    drawdowns = 1.0 - wealth / peaks
    return float(np.max(drawdowns))
