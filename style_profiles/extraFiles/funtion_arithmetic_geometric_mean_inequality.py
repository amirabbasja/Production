"""Arithmetic–geometric mean inequality.

Standalone mathematical Python file, topic 90 of 200.

The geometric mean is computed in logarithmic space to reduce overflow.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The geometric mean is computed in logarithmic space to reduce overflow.


def sides(values):
    """Return the mathematical lower and upper sides of the inequality."""
    values = np.asarray(values, float)
    if values.size == 0 or np.any(values < 0):
        raise ValueError("Require a nonempty array of nonnegative values")
    lower = 0.0 if np.any(values == 0) else np.exp(np.mean(np.log(values)))
    upper = np.mean(values)
    return float(lower), float(upper)


def gap(values):
    """Return the nonnegative theoretical slack, subject to roundoff."""
    lower, upper = sides(values)
    return upper - lower


def normalized_gap(values):
    """Scale the slack for comparing problems of different magnitudes."""
    lower, upper = sides(values)
    return (upper - lower) / max(1.0, abs(lower), abs(upper))


def equality_report(values):
    """Report approximate numerical equality without a symbolic proof.

    Relative and absolute tolerances are both used. Near equality can
    reflect rounding, so interpret this result in its mathematical context.
    """
    lower, upper = sides(values)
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
