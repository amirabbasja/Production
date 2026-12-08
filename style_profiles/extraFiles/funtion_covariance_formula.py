"""Covariance formula.

Standalone mathematical Python file, topic 144 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Covariance formula: keep related calculations together in this standalone file.


def covariance(first, second, ddof=1):
    """Compute centered sample covariance with a configurable divisor."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.ndim != 1 or first.shape != second.shape or not 0 <= ddof < len(first):
        raise ValueError("Use matching vectors and a valid ddof")
    return float(
        np.dot(first - first.mean(), second - second.mean()) / (len(first) - ddof)
    )


def matrix(observations, ddof=1):
    """Return a covariance matrix when rows are observations."""
    observations = np.asarray(observations, float)
    if observations.ndim != 2 or not 0 <= ddof < observations.shape[0]:
        raise ValueError("Use a matrix with more observations than ddof")
    centered = observations - observations.mean(axis=0)
    return centered.T @ centered / (len(observations) - ddof)


def weighted(first, second, probabilities):
    """Compute population covariance for a finite joint support."""
    first, second, probabilities = map(
        lambda x: np.asarray(x, float), (first, second, probabilities)
    )
    if first.shape != second.shape or first.shape != probabilities.shape:
        raise ValueError("All arrays must have matching shapes")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1):
        raise ValueError("Probabilities must be normalized")
    first_mean, second_mean = (
        np.sum(first * probabilities),
        np.sum(second * probabilities),
    )
    return float(np.sum(probabilities * (first - first_mean) * (second - second_mean)))


def affine_transform(covariance_matrix, linear_map):
    """Propagate covariance through Y=A X+b; the offset has no effect."""
    cov, linear = np.asarray(covariance_matrix, float), np.asarray(linear_map, float)
    if (
        cov.ndim != 2
        or cov.shape[0] != cov.shape[1]
        or linear.ndim != 2
        or linear.shape[1] != cov.shape[0]
    ):
        raise ValueError("Matrix dimensions do not agree")
    return linear @ cov @ linear.T


def shrinkage(observations, amount=0.1, ddof=1):
    """Blend sample covariance with a scaled identity matrix."""
    if not 0 <= amount <= 1:
        raise ValueError("amount must lie in [0,1]")
    cov = matrix(observations, ddof)
    target = np.eye(cov.shape[0]) * np.trace(cov) / cov.shape[0]
    return (1 - amount) * cov + amount * target
