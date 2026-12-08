"""Shannon entropy formula.

Standalone mathematical Python file, topic 146 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Shannon entropy formula: keep related calculations together in this standalone file.


def normalized(probabilities):
    """Validate a finite, nonnegative probability vector."""
    probabilities = np.asarray(probabilities, float)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("Supply a nonempty probability vector")
    if (
        np.any(~np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1)
    ):
        raise ValueError("Probabilities must be finite and normalized")
    return probabilities


def entropy(probabilities, base=2):
    """Compute -sum(p log p), taking zero-log-zero as zero."""
    probabilities = normalized(probabilities)
    if base <= 0 or base == 1:
        raise ValueError("Logarithm base must be positive and different from one")
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)) / np.log(base))


def joint_entropy(joint, base=2):
    """Flatten a joint table while retaining the probability normalization."""
    return entropy(np.asarray(joint).ravel(), base)


def conditional_entropy(joint, base=2):
    """Return H(Y|X) for rows X and columns Y."""
    joint = np.asarray(joint, float)
    if joint.ndim != 2:
        raise ValueError("Supply a two-dimensional joint table")
    return joint_entropy(joint, base) - entropy(joint.sum(axis=1), base)


def mutual_information(joint, base=2):
    """Compute H(X)+H(Y)-H(X,Y)."""
    joint = np.asarray(joint, float)
    if joint.ndim != 2:
        raise ValueError("Supply a two-dimensional joint table")
    return (
        entropy(joint.sum(axis=0), base)
        + entropy(joint.sum(axis=1), base)
        - joint_entropy(joint, base)
    )


def perplexity(probabilities, base=2):
    """Return the effective number of equally likely outcomes."""
    return base ** entropy(probabilities, base)


def empirical_entropy(labels, base=2):
    """Estimate entropy from observed category frequencies."""
    _, counts = np.unique(labels, return_counts=True)
    if not counts.size:
        raise ValueError("Labels cannot be empty")
    return entropy(counts / counts.sum(), base)
