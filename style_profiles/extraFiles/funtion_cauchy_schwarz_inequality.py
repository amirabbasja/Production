"""Cauchy–Schwarz inequality.

Standalone mathematical Python file, topic 85 of 200.

Complex inner products use conjugation on the first argument.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Complex inner products use conjugation on the first argument.


def sides(x, y):
    """Return the mathematical lower and upper sides of the inequality."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        raise ValueError("Vectors must have matching shapes")
    lower = abs(np.vdot(x, y)) ** 2
    upper = float(np.vdot(x, x).real * np.vdot(y, y).real)
    return float(lower), float(upper)


def gap(x, y):
    """Return the nonnegative theoretical slack, subject to roundoff."""
    lower, upper = sides(x, y)
    return upper - lower


def normalized_gap(x, y):
    """Scale the slack for comparing problems of different magnitudes."""
    lower, upper = sides(x, y)
    return (upper - lower) / max(1.0, abs(lower), abs(upper))


def equality_report(x, y):
    """Report approximate numerical equality without a symbolic proof.

    Relative and absolute tolerances are both used. Near equality can
    reflect rounding, so interpret this result in its mathematical context.
    """
    lower, upper = sides(x, y)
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
