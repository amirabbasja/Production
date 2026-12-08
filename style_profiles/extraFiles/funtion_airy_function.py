"""Airy function.

Standalone mathematical Python file, topic 72 of 200.

Scaled Airy values follow SciPy conventions and are not the original solutions.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import special

# Scaled Airy values follow SciPy conventions and are not the original solutions.


def values(x):
    """Return Ai, Ai derivative, Bi and Bi derivative in that order."""
    return special.airy(np.asarray(x))


def scaled_values(x):
    """Return exponentially scaled values for large-argument analysis."""
    return special.airye(np.asarray(x))


def second_derivatives(x):
    """Use the defining Airy differential equation y''=xy."""
    ai, _, bi, _ = values(x)
    return np.asarray(x) * ai, np.asarray(x) * bi


def zeros(count=5, kind="Ai"):
    """Return negative real zeros and derivative zeros."""
    if count < 1 or kind not in ("Ai", "Bi"):
        raise ValueError("Choose positive count and kind Ai or Bi")
    result = special.ai_zeros(count) if kind == "Ai" else special.bi_zeros(count)
    return {"zeros": result[0], "derivative_zeros": result[1]}


def wronskian(x):
    """Evaluate Ai(x) Bi'(x) - Ai'(x) Bi(x), theoretically 1/pi."""
    ai, aip, bi, bip = values(x)
    return ai * bip - aip * bi


def linear_solution(x, first=1, second=0):
    """Form a general linear combination solving the Airy equation."""
    ai, _, bi, _ = values(x)
    return first * ai + second * bi


def initial_value_solution(x, y0, derivative0):
    """Select coefficients from initial data at x=0."""
    ai, aip, bi, bip = values(0.0)
    coefficients = np.linalg.solve([[ai, bi], [aip, bip]], [y0, derivative0])
    return linear_solution(x, *coefficients)
