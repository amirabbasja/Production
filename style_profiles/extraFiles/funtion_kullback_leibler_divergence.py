"""Kullback–Leibler divergence.

Standalone mathematical Python file, topic 147 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Kullback–Leibler divergence: keep related calculations together in this standalone
# file.


def _pair(first, second):
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.ndim != 1 or first.shape != second.shape or first.size == 0:
        raise ValueError("Use matching nonempty probability vectors")
    if np.any(~np.isfinite(first)) or np.any(~np.isfinite(second)):
        raise ValueError("Probabilities must be finite")
    if (
        np.any(first < 0)
        or np.any(second < 0)
        or not np.isclose(first.sum(), 1)
        or not np.isclose(second.sum(), 1)
    ):
        raise ValueError("Both vectors must be normalized and nonnegative")
    return first, second


def divergence(first, second, base=np.e):
    """Compute D_KL(first || second), respecting support mismatches."""
    first, second = _pair(first, second)
    if base <= 1:
        raise ValueError("Use a logarithm base greater than one")
    positive = first > 0
    if np.any(second[positive] == 0):
        return math.inf
    return float(
        np.sum(first[positive] * np.log(first[positive] / second[positive]))
        / np.log(base)
    )


def cross_entropy(first, second, base=np.e):
    """Return the expected coding cost under the second distribution."""
    first, second = _pair(first, second)
    if base <= 1:
        raise ValueError("Use a logarithm base greater than one")
    positive = first > 0
    if np.any(second[positive] == 0):
        return math.inf
    return float(-np.sum(first[positive] * np.log(second[positive])) / np.log(base))


def jensen_shannon(first, second, base=2):
    """Compute the symmetric divergence through the equal-weight mixture."""
    first, second = _pair(first, second)
    mixture = (first + second) / 2
    return (divergence(first, mixture, base) + divergence(second, mixture, base)) / 2


def smooth(probabilities, pseudocount=1e-6):
    """Add a positive pseudocount and renormalize a probability vector."""
    probabilities = np.asarray(probabilities, float)
    if (
        probabilities.ndim != 1
        or probabilities.size == 0
        or np.any(probabilities < 0)
        or pseudocount <= 0
    ):
        raise ValueError("Require nonnegative values and a positive pseudocount")
    adjusted = probabilities + pseudocount
    return adjusted / adjusted.sum()
