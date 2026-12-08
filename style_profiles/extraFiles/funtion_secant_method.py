"""Secant method.

Standalone mathematical Python file, topic 187 of 200.

The unconstrained secant method can leave the initial interval and fail to converge.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The unconstrained secant method can leave the initial interval and fail to converge.


def solve(function, first, second, tolerance=1e-10, max_iterations=100):
    """Approximate a root using successive divided-difference slopes."""
    if first == second or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Use distinct starting points and positive budgets")
    previous, current = float(first), float(second)
    f_previous, f_current = float(function(previous)), float(function(current))
    history = []
    for iteration in range(max_iterations):
        if not math.isfinite(f_current) or not math.isfinite(f_previous):
            raise ArithmeticError("Function values must be finite")
        history.append({"iteration": iteration, "x": current, "residual": f_current})
        if abs(f_current) <= tolerance:
            return {"root": current, "history": history}
        denominator = f_current - f_previous
        if denominator == 0:
            raise ArithmeticError("Repeated function values give a zero secant slope")
        candidate = current - f_current * (current - previous) / denominator
        if not math.isfinite(candidate):
            raise ArithmeticError("The secant step is nonfinite")
        previous, current = current, candidate
        f_previous, f_current = f_current, float(function(current))
    if abs(f_current) <= tolerance:
        return {"root": current, "history": history}
    raise ArithmeticError("Secant iteration exhausted its budget")


def regula_falsi(function, lower, upper, tolerance=1e-10, max_iterations=500):
    """Preserve a sign-changing bracket using false-position updates."""
    if lower >= upper or tolerance <= 0:
        raise ValueError("Invalid bracket or tolerance")
    fl, fu = function(lower), function(upper)
    if fl == 0:
        return lower
    if fu == 0:
        return upper
    if (fl > 0) == (fu > 0):
        raise ValueError("Require opposite endpoint signs")
    for _ in range(max_iterations):
        point = (lower * fu - upper * fl) / (fu - fl)
        value = function(point)
        if abs(value) <= tolerance:
            return point
        if (value > 0) == (fl > 0):
            lower, fl = point, value
        else:
            upper, fu = point, value
    raise ArithmeticError("False position exhausted its budget")
