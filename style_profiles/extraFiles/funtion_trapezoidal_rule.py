"""Trapezoidal rule.

Standalone mathematical Python file, topic 197 of 200.

Romberg extrapolation assumes a smooth integrand with an even-power trapezoid error expansion.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Romberg extrapolation assumes a smooth integrand with an even-power trapezoid error
# expansion.


def integrate(function, lower, upper, intervals=100):
    """Apply composite trapezoidal quadrature on a uniform grid."""
    if not isinstance(intervals, int) or intervals < 1:
        raise ValueError("intervals must be a positive integer")
    grid = np.linspace(lower, upper, intervals + 1)
    values = np.asarray([function(x) for x in grid])
    return (
        (upper - lower)
        / intervals
        * (0.5 * values[0] + np.sum(values[1:-1], axis=0) + 0.5 * values[-1])
    )


def sampled(points, values):
    """Integrate scalar values on a possibly nonuniform increasing grid."""
    points, values = np.asarray(points, float), np.asarray(values)
    if (
        points.ndim != 1
        or points.shape != values.shape
        or len(points) < 2
        or np.any(np.diff(points) <= 0)
    ):
        raise ValueError("Use matching samples on a strictly increasing grid")
    return np.sum(np.diff(points) * (values[:-1] + values[1:]) / 2)


def cumulative(points, values):
    """Return the cumulative integral, beginning at zero."""
    sampled(points, values)
    points, values = np.asarray(points), np.asarray(values)
    panels = np.diff(points) * (values[:-1] + values[1:]) / 2
    return np.concatenate(([0], np.cumsum(panels)))


def error_bound(second_derivative_bound, lower, upper, intervals):
    """Return a classical global error bound using a derivative supremum."""
    if second_derivative_bound < 0 or intervals < 1:
        raise ValueError("Invalid derivative bound or interval count")
    step = abs(upper - lower) / intervals
    return abs(upper - lower) * step**2 * second_derivative_bound / 12


def romberg(function, lower, upper, levels=6):
    """Build the Richardson extrapolation table from trapezoid estimates."""
    if levels < 1:
        raise ValueError("levels must be positive")
    table = []
    for level in range(levels):
        row = [integrate(function, lower, upper, 2**level)]
        for column in range(1, level + 1):
            row.append(
                row[-1] + (row[-1] - table[level - 1][column - 1]) / (4**column - 1)
            )
        table.append(row)
    return {"value": table[-1][-1], "table": table}
