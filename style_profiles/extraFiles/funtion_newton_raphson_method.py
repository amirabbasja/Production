"""Newton–Raphson method.

Standalone mathematical Python file, topic 185 of 200.

Local convergence depends on the initial point and root conditioning; no global convergence is guaranteed.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Local convergence depends on the initial point and root conditioning; no global
# convergence is guaranteed.


def solve(function, derivative, initial, tolerance=1e-10, max_iterations=100):
    """Find a scalar root using analytic or caller-supplied derivatives."""
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Require positive tolerance and iteration budget")
    x = float(initial)
    history = []
    for iteration in range(max_iterations):
        value = float(function(x))
        history.append({"iteration": iteration, "x": x, "residual": value})
        if not math.isfinite(value):
            raise ArithmeticError("Function returned a nonfinite value")
        if abs(value) <= tolerance:
            return {"root": x, "iterations": iteration, "history": history}
        slope = float(derivative(x))
        if not math.isfinite(slope) or slope == 0:
            raise ArithmeticError("A finite nonzero derivative is required")
        candidate = x - value / slope
        if not math.isfinite(candidate):
            raise ArithmeticError("Newton iteration left the finite real domain")
        x = candidate
    if abs(function(x)) <= tolerance:
        return {"root": x, "iterations": max_iterations, "history": history}
    raise ArithmeticError("Newton iteration exhausted its budget")


def modified_newton(function, derivative, initial, multiplicity=1, **options):
    """Use a known root multiplicity to accelerate repeated-root convergence."""
    if multiplicity < 1:
        raise ValueError("Multiplicity must be positive")
    return solve(function, lambda x: derivative(x) / multiplicity, initial, **options)


def numerical_derivative(function, step=1e-5):
    """Create a centered finite-difference derivative callback."""
    if step <= 0:
        raise ValueError("step must be positive")
    return lambda x: (function(x + step) - function(x - step)) / (2 * step)


def polynomial_root(coefficients, initial, **options):
    """Specialize Newton iteration to a polynomial and its exact derivative."""
    coefficients = np.asarray(coefficients)
    derivative = np.polyder(coefficients)
    return solve(
        lambda x: np.polyval(coefficients, x),
        lambda x: np.polyval(derivative, x),
        initial,
        **options,
    )
