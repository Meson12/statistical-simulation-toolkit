"""Monte Carlo pricing of European options under geometric Brownian motion."""

from dataclasses import dataclass
from math import erf, exp, log, sqrt
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class MonteCarloEstimate:
    price: float
    standard_error: float
    confidence_interval_95: tuple[float, float]
    n_paths: int
    antithetic: bool


def _validate_option_inputs(
    spot: float, strike: float, rate: float, volatility: float,
    time_to_maturity: float, option_type: str,
) -> None:
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if volatility < 0 or time_to_maturity < 0:
        raise ValueError("volatility and time_to_maturity cannot be negative")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")


def black_scholes_price(
    spot: float, strike: float, rate: float, volatility: float,
    time_to_maturity: float, option_type: OptionType = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Return the Black–Scholes price with continuous dividend yield."""
    _validate_option_inputs(spot, strike, rate, volatility, time_to_maturity, option_type)
    if volatility == 0 or time_to_maturity == 0:
        forward_spot = spot * exp((rate - dividend_yield) * time_to_maturity)
        payoff = max(forward_spot - strike, 0.0) if option_type == "call" else max(strike - forward_spot, 0.0)
        return exp(-rate * time_to_maturity) * payoff

    sigma_root_t = volatility * sqrt(time_to_maturity)
    d1 = (log(spot / strike) + (rate - dividend_yield + 0.5 * volatility**2) * time_to_maturity) / sigma_root_t
    d2 = d1 - sigma_root_t
    normal_cdf = lambda x: 0.5 * (1.0 + erf(x / sqrt(2.0)))
    if option_type == "call":
        return spot * exp(-dividend_yield * time_to_maturity) * normal_cdf(d1) - strike * exp(-rate * time_to_maturity) * normal_cdf(d2)
    return strike * exp(-rate * time_to_maturity) * normal_cdf(-d2) - spot * exp(-dividend_yield * time_to_maturity) * normal_cdf(-d1)


def price_european_option(
    spot: float, strike: float, rate: float, volatility: float,
    time_to_maturity: float, option_type: OptionType = "call",
    n_paths: int = 100_000, seed: int | None = None,
    antithetic: bool = True, dividend_yield: float = 0.0,
) -> MonteCarloEstimate:
    """Estimate a European option price using risk-neutral GBM paths.

    With antithetic=True, n_paths denotes the total number of terminal
    prices (and must be even); paired payoffs are averaged before estimating
    the standard error.
    """
    _validate_option_inputs(spot, strike, rate, volatility, time_to_maturity, option_type)
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even when antithetic=True")
    if time_to_maturity == 0 or volatility == 0:
        exact = black_scholes_price(spot, strike, rate, volatility, time_to_maturity, option_type, dividend_yield)
        return MonteCarloEstimate(exact, 0.0, (exact, exact), n_paths, antithetic)

    rng = np.random.default_rng(seed)
    drift = (rate - dividend_yield - 0.5 * volatility**2) * time_to_maturity
    diffusion = volatility * sqrt(time_to_maturity)
    if antithetic:
        half = n_paths // 2
        z = rng.standard_normal(half)
        terminal = np.concatenate((spot * np.exp(drift + diffusion * z), spot * np.exp(drift - diffusion * z)))
    else:
        z = rng.standard_normal(n_paths)
        terminal = spot * np.exp(drift + diffusion * z)

    if option_type == "call":
        payoffs = np.maximum(terminal - strike, 0.0)
    else:
        payoffs = np.maximum(strike - terminal, 0.0)
    discounted = exp(-rate * time_to_maturity) * payoffs
    if antithetic:
        observations = 0.5 * (discounted[: n_paths // 2] + discounted[n_paths // 2 :])
    else:
        observations = discounted
    estimate = float(np.mean(observations))
    standard_error = float(np.std(observations, ddof=1) / sqrt(observations.size))
    half_width = 1.96 * standard_error
    return MonteCarloEstimate(
        price=estimate,
        standard_error=standard_error,
        confidence_interval_95=(estimate - half_width, estimate + half_width),
        n_paths=n_paths,
        antithetic=antithetic,
    )
