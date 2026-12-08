"""Simpson's rule.

Standalone mathematical Python file, topic 196 of 200.

The fourth-order error estimate requires sufficient smoothness and can be unreliable for singular integrands.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The fourth-order error estimate requires sufficient smoothness and can be unreliable
# for singular integrands.


def integrate(function, lower, upper, intervals=100):
    """Apply composite Simpson quadrature with a positive even interval count."""
    if not isinstance(intervals, int) or intervals < 2 or intervals % 2:
        raise ValueError("intervals must be a positive even integer")
    grid = np.linspace(lower, upper, intervals + 1)
    values = np.asarray([function(x) for x in grid])
    return (
        (upper - lower)
        / (3 * intervals)
        * (
            values[0]
            + values[-1]
            + 4 * np.sum(values[1:-1:2], axis=0)
            + 2 * np.sum(values[2:-1:2], axis=0)
        )
    )


def sampled(values, spacing):
    """Integrate equally spaced scalar samples with an odd sample count."""
    values = np.asarray(values)
    if values.ndim != 1 or len(values) < 3 or len(values) % 2 == 0 or spacing <= 0:
        raise ValueError("Use an odd sample count >=3 and positive spacing")
    return (
        spacing
        / 3
        * (values[0] + values[-1] + 4 * values[1:-1:2].sum() + 2 * values[2:-1:2].sum())
    )


def error_bound(fourth_derivative_bound, lower, upper, intervals):
    """Return the classical composite bound for a valid derivative supremum."""
    if fourth_derivative_bound < 0 or intervals < 2 or intervals % 2:
        raise ValueError("Invalid derivative bound or interval count")
    step = abs(upper - lower) / intervals
    return abs(upper - lower) * step**4 * fourth_derivative_bound / 180


def refine(function, lower, upper, intervals=20, tolerance=1e-10, max_refinements=15):
    """Double the mesh until the Richardson estimate reaches tolerance."""
    if tolerance <= 0 or max_refinements < 1:
        raise ValueError("Invalid tolerance or refinement budget")
    coarse = integrate(function, lower, upper, intervals)
    for _ in range(max_refinements):
        intervals *= 2
        fine = integrate(function, lower, upper, intervals)
        error = abs(fine - coarse) / 15
        if error <= tolerance:
            return {
                "value": fine + (fine - coarse) / 15,
                "error_estimate": error,
                "intervals": intervals,
            }
        coarse = fine
    raise ArithmeticError("Refinement did not reach the requested tolerance")


def simpson_three_eighths(function, lower, upper):
    """Integrate one cubic panel using the Simpson 3/8 weights."""
    step = (upper - lower) / 3
    return (
        3
        * step
        / 8
        * (
            function(lower)
            + 3 * function(lower + step)
            + 3 * function(lower + 2 * step)
            + function(upper)
        )
    )
