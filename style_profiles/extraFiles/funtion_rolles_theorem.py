"""Rolle's theorem.

Standalone mathematical Python file, topic 103 of 200.

Symbolic candidates do not establish continuity or differentiability hypotheses.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Symbolic candidates do not establish continuity or differentiability hypotheses.


def secant_slope(expression, variable, lower, upper):
    """Compute the average rate of change on a nondegenerate interval."""
    if not bool(sp.sympify(upper > lower)):
        raise ValueError("Require lower < upper")
    expression = sp.sympify(expression)
    return sp.simplify(
        (expression.subs(variable, upper) - expression.subs(variable, lower))
        / (upper - lower)
    )


def candidates(expression, variable, lower, upper):
    """Return symbolic witnesses satisfying the theorem's derivative equation."""
    slope = secant_slope(expression, variable, lower, upper)
    if sp.simplify(slope) != 0:
        raise ValueError("Rolle requires equal endpoint values")
    solutions = sp.solveset(
        sp.diff(expression, variable) - slope,
        variable,
        domain=sp.Interval.open(lower, upper),
    )
    return solutions


def derivative_equation(expression, variable, lower, upper):
    """Expose the exact equation whose interior solutions are witnesses."""
    return sp.Eq(
        sp.diff(expression, variable), secant_slope(expression, variable, lower, upper)
    )


def endpoint_values(expression, variable, lower, upper):
    """Return exact endpoint data used to establish the average slope."""
    return expression.subs(variable, lower), expression.subs(variable, upper)


def numerical_witness(expression, variable, lower, upper):
    """Locate one witness when the derivative equation changes sign.

    The theorem guarantees existence under its hypotheses, but a chosen
    bracket need not change sign when a derivative merely touches zero.
    """
    from scipy.optimize import brentq

    slope = secant_slope(expression, variable, lower, upper)
    if sp.simplify(slope) != 0:
        raise ValueError("Rolle requires equal endpoint values")
    callback = sp.lambdify(variable, sp.diff(expression, variable) - slope, "numpy")
    point = brentq(callback, float(lower), float(upper))
    if not float(lower) < point < float(upper):
        raise ArithmeticError("The numerical solution is not an interior witness")
    return point
