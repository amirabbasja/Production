"""Hölder's inequality.

Standalone mathematical Python file, topic 88 of 200.

Uses conjugate exponents p,q with 1/p+1/q=1; endpoint exponents are excluded.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Uses conjugate exponents p,q with 1/p+1/q=1; endpoint exponents are excluded.


def sides(x, y, p=2):
    """Return the mathematical lower and upper sides of the inequality."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or p <= 1:
        raise ValueError("Use matching vectors and finite p > 1")
    q = p / (p - 1)
    lower = np.sum(np.abs(x * y))
    upper = np.sum(np.abs(x) ** p) ** (1 / p) * np.sum(np.abs(y) ** q) ** (1 / q)
    return float(lower), float(upper)


def gap(x, y, p=2):
    """Return the nonnegative theoretical slack, subject to roundoff."""
    lower, upper = sides(x, y, p)
    return upper - lower


def normalized_gap(x, y, p=2):
    """Scale the slack for comparing problems of different magnitudes."""
    lower, upper = sides(x, y, p)
    return (upper - lower) / max(1.0, abs(lower), abs(upper))


def equality_report(x, y, p=2):
    """Report approximate numerical equality without a symbolic proof.

    Relative and absolute tolerances are both used. Near equality can
    reflect rounding, so interpret this result in its mathematical context.
    """
    lower, upper = sides(x, y, p)
    scale = max(1.0, abs(lower), abs(upper))
    slack = upper - lower
    return {
        "lower": lower,
        "upper": upper,
        "slack": slack,
        "relative_slack": slack / scale,
        "approximately_equal": abs(slack) <= 1e-10 * scale,
        "numerically_consistent": slack >= -1e-10 * scale,
    }
