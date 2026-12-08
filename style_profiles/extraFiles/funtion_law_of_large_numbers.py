"""Law of large numbers.

Standalone mathematical Python file, topic 153 of 200.

A finite observed trajectory does not prove almost-sure convergence; theorem assumptions remain essential.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# A finite observed trajectory does not prove almost-sure convergence; theorem
# assumptions remain essential.


def running_means(samples):
    """Return every finite-prefix mean of a one-dimensional sequence."""
    samples = np.asarray(samples, float)
    if samples.ndim != 1 or not samples.size:
        raise ValueError("Supply a nonempty observation vector")
    return np.cumsum(samples) / np.arange(1, len(samples) + 1)


def convergence_path(samples, population_mean):
    """Track signed errors without claiming that they decrease monotonically."""
    means = running_means(samples)
    return {
        "count": np.arange(1, len(means) + 1),
        "mean": means,
        "error": means - population_mean,
        "absolute_error": np.abs(means - population_mean),
    }


def weak_law_bound(variance, count, tolerance):
    """Apply Chebyshev to the mean of independent equal-variance observations."""
    if variance < 0 or count < 1 or tolerance <= 0:
        raise ValueError("Invalid variance, count or tolerance")
    return min(1.0, variance / (count * tolerance**2))


def required_sample_size(variance, tolerance, failure_probability):
    """Choose a conservative sample size for the weak-law bound."""
    if variance < 0 or tolerance <= 0 or not 0 < failure_probability < 1:
        raise ValueError("Invalid accuracy or probability target")
    return max(1, math.ceil(variance / (failure_probability * tolerance**2)))


def simulate_paths(sampler, length=1000, paths=10, seed=None):
    """Return multiple empirical convergence paths from sampler(rng,size)."""
    if length < 1 or paths < 1:
        raise ValueError("length and paths must be positive")
    observations = np.asarray(
        sampler(np.random.default_rng(seed), (paths, length)), float
    )
    if observations.shape != (paths, length):
        raise ValueError("Unexpected sampler output shape")
    return np.cumsum(observations, axis=1) / np.arange(1, length + 1)


def tail_maximum_error(samples, population_mean):
    """Measure the largest observed error after each finite prefix."""
    errors = np.abs(running_means(samples) - population_mean)
    return np.maximum.accumulate(errors[::-1])[::-1]
