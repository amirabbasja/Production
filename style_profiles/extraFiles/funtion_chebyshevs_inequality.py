"""Chebyshev's inequality.

Standalone mathematical Python file, topic 149 of 200.

Bounds a two-sided deviation from a finite mean using finite variance.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Bounds a two-sided deviation from a finite mean using finite variance.


def bound(variance, deviation):
    """Return the theorem's probability upper bound, clipped at one."""
    if variance < 0 or deviation <= 0:
        raise ValueError("Parameters violate this bound's assumptions")
    return min(1.0, variance / deviation**2)


def required_threshold(variance, probability):
    """Invert the bound for a requested upper-tail probability level."""
    if variance < 0 or not 0 < probability < 1:
        raise ValueError("Invalid moment, sample size or probability level")
    return math.sqrt(variance / probability)


def log_bound(variance, deviation):
    """Return the log bound; underflowed zero values map to -infinity."""
    value = bound(variance, deviation)
    return math.log(value) if value > 0 else -math.inf


def report(variance, deviation):
    """Return the upper bound and complementary lower coverage guarantee.

    These guarantees depend on the mathematical assumptions described
    above. They are bounds rather than exact tail probabilities.
    """
    value = bound(variance, deviation)
    return {
        "tail_upper_bound": value,
        "coverage_lower_bound": 1 - value,
        "log_tail_upper_bound": math.log(value) if value else -math.inf,
    }


def threshold_report(variance, probability):
    """Describe the conservative threshold implied by the target level."""
    threshold = required_threshold(variance, probability)
    return {"threshold": threshold, "target_tail_probability": probability}
