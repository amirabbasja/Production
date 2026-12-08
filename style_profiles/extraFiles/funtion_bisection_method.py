"""Bisection method.

Standalone mathematical Python file, topic 186 of 200.

Continuity on the bracket is required; a sign jump alone does not establish a root.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Continuity on the bracket is required; a sign jump alone does not establish a root.


def solve(function, lower, upper, tolerance=1e-10, max_iterations=200):
    """Shrink a continuous sign-changing bracket until its half-width is small."""
    if lower >= upper or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid bracket, tolerance or iteration budget")
    left, right = float(function(lower)), float(function(upper))
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("Endpoint values must be finite")
    if left == 0:
        return {"root": lower, "bracket": (lower, lower), "history": []}
    if right == 0:
        return {"root": upper, "bracket": (upper, upper), "history": []}
    if (left > 0) == (right > 0):
        raise ValueError("Endpoint signs must differ")
    history = []
    for iteration in range(max_iterations):
        middle = lower + (upper - lower) / 2
        value = float(function(middle))
        if not math.isfinite(value):
            raise ArithmeticError("Interior function values must be finite")
        history.append(
            {
                "iteration": iteration,
                "lower": lower,
                "upper": upper,
                "middle": middle,
                "value": value,
            }
        )
        if value == 0 or (upper - lower) / 2 <= tolerance:
            return {"root": middle, "bracket": (lower, upper), "history": history}
        if (value > 0) == (left > 0):
            lower, left = middle, value
        else:
            upper, right = middle, value
    raise ArithmeticError("Bisection exhausted its iteration budget")


def iterations_required(lower, upper, tolerance):
    """Return a sufficient number of halvings for the half-width target."""
    if lower >= upper or tolerance <= 0:
        raise ValueError("Invalid interval or tolerance")
    return max(0, math.ceil(math.log2((upper - lower) / (2 * tolerance))))


def scan_brackets(function, points):
    """Locate sign-changing consecutive intervals on an increasing sample grid."""
    points = np.asarray(points, float)
    if points.ndim != 1 or len(points) < 2 or np.any(np.diff(points) <= 0):
        raise ValueError("Supply a strictly increasing grid")
    values = [function(point) for point in points]
    return [
        (points[k], points[k + 1])
        for k in range(len(points) - 1)
        if values[k] == 0
        or values[k + 1] == 0
        or (values[k] > 0) != (values[k + 1] > 0)
    ]
