"""Maclaurin series.

Standalone mathematical Python file, topic 100 of 200.

A function can be smooth at zero without equaling its Maclaurin series.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# A function can be smooth at zero without equaling its Maclaurin series.


def series(expression, variable, order=8):
    """Expand about zero while retaining the symbolic order term."""
    if order < 1:
        raise ValueError("order must be positive")
    return sp.series(expression, variable, 0, order)


def polynomial(expression, variable, order=8):
    """Remove the remainder order for numerical evaluation."""
    return series(expression, variable, order).removeO()


def coefficient(expression, variable, degree):
    """Extract an exact Maclaurin coefficient using derivatives at zero."""
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return sp.diff(expression, variable, degree).subs(variable, 0) / sp.factorial(
        degree
    )


def partial_sums(expression, variable, point, count=8):
    """Track convergence or divergence through successive partial sums."""
    if count < 1:
        raise ValueError("count must be positive")
    total = 0
    result = []
    for degree in range(count):
        total += coefficient(expression, variable, degree) * point**degree
        result.append(sp.N(total))
    return result


def parity(expression, variable):
    """Recognize even and odd functions using symbolic simplification."""
    if sp.simplify(expression.subs(variable, -variable) - expression) == 0:
        return "even"
    if sp.simplify(expression.subs(variable, -variable) + expression) == 0:
        return "odd"
    return "neither_or_unknown"


def pade(expression, variable, numerator_degree=3, denominator_degree=3):
    """Build a rational approximant from the initial Taylor coefficients."""
    from scipy.interpolate import pade as scipy_pade

    count = numerator_degree + denominator_degree + 1
    values = [float(coefficient(expression, variable, k)) for k in range(count)]
    return scipy_pade(values, denominator_degree, numerator_degree)
