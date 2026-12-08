"""Markov's inequality.

Standalone mathematical Python file, topic 148 of 200.

The random variable must be nonnegative almost surely.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The random variable must be nonnegative almost surely.


def bound(mean, threshold):
    """Return the theorem's probability upper bound, clipped at one."""
    if mean < 0 or threshold <= 0:
        raise ValueError("Parameters violate this bound's assumptions")
    return min(1.0, mean / threshold)


def required_threshold(mean, probability):
    """Invert the bound for a requested upper-tail probability level."""
    if mean < 0 or not 0 < probability < 1:
        raise ValueError("Invalid moment, sample size or probability level")
    return mean / probability


def log_bound(mean, threshold):
    """Return the log bound; underflowed zero values map to -infinity."""
    value = bound(mean, threshold)
    return math.log(value) if value > 0 else -math.inf


def report(mean, threshold):
    """Return the upper bound and complementary lower coverage guarantee.

    These guarantees depend on the mathematical assumptions described
    above. They are bounds rather than exact tail probabilities.
    """
    value = bound(mean, threshold)
    return {
        "tail_upper_bound": value,
        "coverage_lower_bound": 1 - value,
        "log_tail_upper_bound": math.log(value) if value else -math.inf,
    }


def threshold_report(mean, probability):
    """Describe the conservative threshold implied by the target level."""
    threshold = required_threshold(mean, probability)
    return {"threshold": threshold, "target_tail_probability": probability}
