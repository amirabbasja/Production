"""Variance formula.

Standalone mathematical Python file, topic 143 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Variance formula: keep related calculations together in this standalone file.


def variance(values, probabilities=None, ddof=0):
    """Compute a centered second moment or an unweighted sample variance."""
    values = np.asarray(values, float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Supply a nonempty vector")
    if probabilities is None:
        if not 0 <= ddof < len(values):
            raise ValueError("ddof must be smaller than the sample size")
        return float(np.sum((values - values.mean()) ** 2) / (len(values) - ddof))
    probabilities = np.asarray(probabilities, float)
    if (
        probabilities.shape != values.shape
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1)
    ):
        raise ValueError("Supply a matching probability vector")
    mean = np.dot(values, probabilities)
    return float(np.dot((values - mean) ** 2, probabilities))


class OnlineVariance:
    """Welford accumulation with a numerically stable merge operation."""

    def __init__(self):
        self.count, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, value):
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        return self

    def merge(self, other):
        if other.count == 0:
            return self
        total = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta * delta * self.count * other.count / total
        self.mean += delta * other.count / total
        self.count = total
        return self

    def value(self, ddof=0):
        if not 0 <= ddof < self.count:
            raise ValueError("Not enough observations for the requested ddof")
        return self.m2 / (self.count - ddof)


def total_variance(weights, conditional_means, conditional_variances):
    """Apply Var(X)=E[Var(X|Y)]+Var(E[X|Y])."""
    weights = np.asarray(weights, float)
    conditional_variances = np.asarray(conditional_variances, float)
    if conditional_variances.shape != weights.shape or np.any(
        conditional_variances < 0
    ):
        raise ValueError("Conditional variances must match and be nonnegative")
    return variance(conditional_means, weights) + float(
        np.dot(weights, conditional_variances)
    )
