"""Hoeffding's inequality.

Standalone mathematical Python file, topic 150 of 200.

Two-sided bound for a mean of independent variables in intervals of common width.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Two-sided bound for a mean of independent variables in intervals of common width.


def bound(count, deviation, width=1):
    """Return the theorem's probability upper bound, clipped at one."""
    if count < 1 or int(count) != count or deviation <= 0 or width <= 0:
        raise ValueError("Parameters violate this bound's assumptions")
    return min(1.0, 2 * math.exp(-2 * count * deviation**2 / width**2))


def required_threshold(count, probability, width=1):
    """Invert the bound for a requested upper-tail probability level."""
    if count < 1 or int(count) != count or not 0 < probability < 1 or width <= 0:
        raise ValueError("Invalid moment, sample size or probability level")
    return width * math.sqrt(math.log(2 / probability) / (2 * count))


def log_bound(count, deviation, width=1):
    """Return the log bound; underflowed zero values map to -infinity."""
    value = bound(count, deviation, width)
    return math.log(value) if value > 0 else -math.inf


def report(count, deviation, width=1):
    """Return the upper bound and complementary lower coverage guarantee.

    These guarantees depend on the mathematical assumptions described
    above. They are bounds rather than exact tail probabilities.
    """
    value = bound(count, deviation, width)
    return {
        "tail_upper_bound": value,
        "coverage_lower_bound": 1 - value,
        "log_tail_upper_bound": math.log(value) if value else -math.inf,
    }


def threshold_report(count, probability, width=1):
    """Describe the conservative threshold implied by the target level."""
    threshold = required_threshold(count, probability, width)
    return {"threshold": threshold, "target_tail_probability": probability}
