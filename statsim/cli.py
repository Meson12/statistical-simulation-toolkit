"""Command-line demonstration."""

from .experiments import running_mean
from .monte_carlo import estimate_pi
from .distributions import sample_normal


def main():
    result = estimate_pi(n=100_000, seed=42)
    print("Monte Carlo estimate of pi")
    print(f"Estimate: {result['estimate']:.6f}")
    print(f"Standard error: {result['standard_error']:.6f}")
    values = sample_normal(n=10_000, seed=42)
    print(f"Normal sample mean: {values.mean():.4f}")
    print(f"Final running mean: {running_mean(values)[-1]:.4f}")


if __name__ == "__main__":
    main()
