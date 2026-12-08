"""Conditional probability formula.

Standalone mathematical Python file, topic 127 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Conditional probability formula: keep related calculations together in this standalone
# file.


def conditional(intersection, conditioning):
    """Evaluate P(A intersection B)/P(B) with probability validation."""
    if not 0 < conditioning <= 1 or not 0 <= intersection <= conditioning:
        raise ValueError(
            "Require 0 <= intersection <= conditioning <= 1 and conditioning > 0"
        )
    return intersection / conditioning


def from_joint(joint, axis=1):
    """Normalize a joint table along one axis; zero-mass slices become NaN."""
    joint = np.asarray(joint, float)
    if joint.ndim != 2 or np.any(joint < 0) or not np.isclose(joint.sum(), 1):
        raise ValueError("Supply a normalized nonnegative joint table")
    if axis not in (0, 1):
        raise ValueError("axis must be zero or one")
    marginal = joint.sum(axis=axis, keepdims=True)
    return np.divide(
        joint, marginal, out=np.full_like(joint, np.nan), where=marginal > 0
    )


def chain_probability(initial, conditional_steps):
    """Multiply P(A1) by supplied successive conditional probabilities."""
    probabilities = [initial, *conditional_steps]
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Every factor must be a probability")
    return math.prod(probabilities)


def independence_gap(joint):
    """Return deviations from the outer product of the marginals."""
    joint = np.asarray(joint, float)
    from_joint(joint)
    independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    return joint - independent


def empirical(event, condition):
    """Estimate conditional probability from equally sized boolean samples."""
    event, condition = np.asarray(event, bool), np.asarray(condition, bool)
    if event.shape != condition.shape or not np.any(condition):
        raise ValueError(
            "Use matching arrays and at least one conditioning observation"
        )
    return float(np.count_nonzero(event & condition) / np.count_nonzero(condition))
