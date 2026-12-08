"""Law of total probability.

Standalone mathematical Python file, topic 126 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Law of total probability: keep related calculations together in this standalone file.


def total_probability(partition, conditional):
    """Average event probabilities over a mutually exclusive partition."""
    partition, conditional = (
        np.asarray(partition, float),
        np.asarray(conditional, float),
    )
    if partition.ndim != 1 or partition.shape != conditional.shape:
        raise ValueError("Use matching one-dimensional vectors")
    if np.any(partition < 0) or not np.isclose(partition.sum(), 1):
        raise ValueError("Partition probabilities must be normalized")
    if np.any(conditional < 0) or np.any(conditional > 1):
        raise ValueError("Conditional values must be probabilities")
    return float(np.dot(partition, conditional))


def contributions(partition, conditional):
    """Return joint-probability contributions from each partition cell."""
    total_probability(partition, conditional)
    return np.asarray(partition) * np.asarray(conditional)


def transition_mixture(prior, transition):
    """Propagate a discrete distribution through a row-stochastic matrix."""
    prior, transition = np.asarray(prior, float), np.asarray(transition, float)
    if transition.ndim != 2 or transition.shape[0] != len(prior):
        raise ValueError("One transition row is required per source state")
    if np.any(transition < 0) or not np.allclose(transition.sum(axis=1), 1):
        raise ValueError("Transition rows must be probability distributions")
    if np.any(prior < 0) or not np.isclose(prior.sum(), 1):
        raise ValueError("The prior must be a probability vector")
    return prior @ transition


def mixture_density(points, weights, densities):
    """Combine arbitrary component densities at common evaluation points."""
    if len(weights) != len(densities):
        raise ValueError("One weight is required per density")
    weights = np.asarray(weights, float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must form a probability vector")
    return sum(weight * density(points) for weight, density in zip(weights, densities))


def complement(partition, conditional):
    """Compute the probability of the complementary event."""
    return 1 - total_probability(partition, conditional)
