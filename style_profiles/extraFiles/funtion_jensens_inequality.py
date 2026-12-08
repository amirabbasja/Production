"""Jensen's inequality.

Standalone mathematical Python file, topic 87 of 200.

The supplied function must be convex on the convex hull of the values.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The supplied function must be convex on the convex hull of the values.


def sides(values, weights, convex_function):
    """Return the mathematical lower and upper sides of the inequality."""
    values, weights = np.asarray(values), np.asarray(weights, float)
    if (
        values.shape != weights.shape
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("Weights must form a probability vector matching the values")
    lower = convex_function(np.dot(weights, values))
    upper = np.dot(weights, convex_function(values))
    return float(lower), float(upper)


def gap(values, weights, convex_function):
    """Return the nonnegative theoretical slack, subject to roundoff."""
    lower, upper = sides(values, weights, convex_function)
    return upper - lower


def normalized_gap(values, weights, convex_function):
    """Scale the slack for comparing problems of different magnitudes."""
    lower, upper = sides(values, weights, convex_function)
    return (upper - lower) / max(1.0, abs(lower), abs(upper))


def equality_report(values, weights, convex_function):
    """Report approximate numerical equality without a symbolic proof.

    Relative and absolute tolerances are both used. Near equality can
    reflect rounding, so interpret this result in its mathematical context.
    """
    lower, upper = sides(values, weights, convex_function)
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
