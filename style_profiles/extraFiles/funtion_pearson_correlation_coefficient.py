"""Pearson correlation coefficient.

Standalone mathematical Python file, topic 145 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Pearson correlation coefficient: keep related calculations together in this standalone
# file.


def correlation(first, second):
    """Compute Pearson's r from centered observations."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.ndim != 1 or first.shape != second.shape or len(first) < 2:
        raise ValueError("Use matching vectors with at least two observations")
    first, second = first - first.mean(), second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator == 0:
        raise ValueError("Constant data has undefined correlation")
    return float(np.clip(np.dot(first, second) / denominator, -1, 1))


def matrix(observations):
    """Compute all pairwise correlations with rows as observations."""
    observations = np.asarray(observations, float)
    if observations.ndim != 2 or observations.shape[0] < 2:
        raise ValueError("Supply an observation matrix")
    centered = observations - observations.mean(axis=0)
    lengths = np.linalg.norm(centered, axis=0)
    if np.any(lengths == 0):
        raise ValueError("Every variable must vary")
    standardized = centered / lengths
    return np.clip(standardized.T @ standardized, -1, 1)


def fisher_transform(r):
    """Map correlations strictly inside (-1,1) to the real line."""
    if np.any(np.abs(r) >= 1):
        raise ValueError("The Fisher transform requires abs(r) < 1")
    return np.arctanh(r)


def confidence_interval(first, second, coverage=0.95):
    """Return an approximate Fisher-z interval under bivariate normality."""
    from scipy.stats import norm

    r = correlation(first, second)
    n = len(first)
    if n <= 3 or not 0 < coverage < 1 or abs(r) >= 1:
        raise ValueError("Require n > 3, interior correlation and valid coverage")
    z = fisher_transform(r)
    delta = norm.ppf((1 + coverage) / 2) / np.sqrt(n - 3)
    return tuple(np.tanh([z - delta, z + delta]))


def partial_correlation(first, second, controls):
    """Correlate residuals after linear regression on common controls."""
    controls = np.asarray(controls, float)
    if controls.ndim == 1:
        controls = controls[:, None]
    design = np.column_stack((np.ones(len(controls)), controls))
    residuals = [
        np.asarray(v) - design @ np.linalg.lstsq(design, v, rcond=None)[0]
        for v in (first, second)
    ]
    return correlation(*residuals)
