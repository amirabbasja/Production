"""Expected value formula.

Standalone mathematical Python file, topic 142 of 200.

All expectations require the corresponding integrability assumptions.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import integrate

# All expectations require the corresponding integrability assumptions.


def discrete(values, probabilities):
    """Compute a weighted expectation on a finite support."""
    values, probabilities = np.asarray(values), np.asarray(probabilities, float)
    if values.shape != probabilities.shape or values.size == 0:
        raise ValueError("Values and probabilities must have matching nonempty shapes")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1):
        raise ValueError("Probabilities must be normalized and nonnegative")
    return np.sum(values * probabilities)


def transformed(values, probabilities, function):
    """Use the law of the unconscious statistician for a finite support."""
    return discrete(function(np.asarray(values)), probabilities)


def continuous(density, lower, upper, function=lambda x: x):
    """Integrate g(x)f(x); return a quadrature value and error estimate."""
    return integrate.quad(lambda x: function(x) * density(x), lower, upper)


def tail_sum(survival, maximum):
    """Approximate E[X] for a nonnegative integer X by sum P(X>k)."""
    if maximum < 1:
        raise ValueError("maximum must be positive")
    terms = np.asarray([survival(k) for k in range(maximum)], float)
    if np.any((terms < 0) | (terms > 1)):
        raise ValueError("Survival values must be probabilities")
    return float(terms.sum())


def empirical(samples, weights=None):
    """Estimate an expectation from observations and optional normalized weights."""
    samples = np.asarray(samples)
    if samples.size == 0:
        raise ValueError("Observations cannot be empty")
    if weights is None:
        return np.mean(samples)
    weights = np.asarray(weights, float)
    if weights.shape != samples.shape or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Weights must match and have positive total mass")
    return np.sum(weights * samples) / weights.sum()


def indicator(probability):
    """The expectation of an event indicator equals the event probability."""
    if not 0 <= probability <= 1:
        raise ValueError("Expected a probability")
    return probability
