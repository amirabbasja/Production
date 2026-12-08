"""Chernoff bound.

Standalone mathematical Python file, topic 151 of 200.

Multiplicative upper-tail bound for a sum of independent Bernoulli variables.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Multiplicative upper-tail bound for a sum of independent Bernoulli variables.


def bound(mean, relative_deviation):
    """Return the theorem's probability upper bound, clipped at one."""
    if mean <= 0 or relative_deviation <= 0:
        raise ValueError("Parameters violate this bound's assumptions")
    return math.exp(
        mean
        * (
            relative_deviation
            - (1 + relative_deviation) * math.log1p(relative_deviation)
        )
    )


def required_threshold(mean, probability):
    """Invert the bound for a requested upper-tail probability level."""
    if mean <= 0 or not 0 < probability < 1:
        raise ValueError("Invalid moment, sample size or probability level")
    return _inverse(mean, probability)


def log_bound(mean, relative_deviation):
    """Return the log bound; underflowed zero values map to -infinity."""
    value = bound(mean, relative_deviation)
    return math.log(value) if value > 0 else -math.inf


def report(mean, relative_deviation):
    """Return the upper bound and complementary lower coverage guarantee.

    These guarantees depend on the mathematical assumptions described
    above. They are bounds rather than exact tail probabilities.
    """
    value = bound(mean, relative_deviation)
    return {
        "tail_upper_bound": value,
        "coverage_lower_bound": 1 - value,
        "log_tail_upper_bound": math.log(value) if value else -math.inf,
    }


def threshold_report(mean, probability):
    """Describe the conservative threshold implied by the target level."""
    threshold = required_threshold(mean, probability)
    return {"threshold": threshold, "target_tail_probability": probability}


def _inverse(mean, probability):
    from scipy.optimize import brentq

    target = math.log(probability)

    def difference(delta):
        return mean * (delta - (1 + delta) * math.log1p(delta)) - target

    upper = 1.0
    while difference(upper) > 0:
        upper *= 2
    return brentq(difference, 0, upper)
