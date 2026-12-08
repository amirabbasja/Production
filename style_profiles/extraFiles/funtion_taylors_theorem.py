"""Taylor's theorem.

Standalone mathematical Python file, topic 99 of 200.

Convergence of an infinite Taylor series requires additional analyticity assumptions.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math
import numpy as np
import sympy as sp

# Convergence of an infinite Taylor series requires additional analyticity assumptions.


def polynomial(expression, variable, center=0, degree=5):
    """Construct a Taylor polynomial by exact symbolic differentiation."""
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    expression = sp.sympify(expression)
    result = 0
    derivative = expression
    for k in range(degree + 1):
        result += (
            derivative.subs(variable, center)
            * (variable - center) ** k
            / sp.factorial(k)
        )
        derivative = sp.diff(derivative, variable)
    return sp.expand(result)


def coefficients(expression, variable, center=0, degree=5):
    """Return ascending coefficients in powers of x-center."""
    return [
        sp.diff(expression, variable, k).subs(variable, center) / sp.factorial(k)
        for k in range(degree + 1)
    ]


def lagrange_bound(derivative_bound, distance, degree):
    """Bound the remainder using a valid (degree+1)-th derivative bound."""
    if derivative_bound < 0 or degree < 0:
        raise ValueError("Bound and degree must be nonnegative")
    return derivative_bound * abs(distance) ** (degree + 1) / math.factorial(degree + 1)


def integral_remainder(expression, variable, point, center=0, degree=5):
    """Return the exact integral-form remainder as an unevaluated integral."""
    t = sp.Dummy("t", real=True)
    derivative = sp.diff(expression, variable, degree + 1).subs(variable, t)
    return sp.Integral(
        derivative * (point - t) ** degree / sp.factorial(degree), (t, center, point)
    )


def evaluate(expression, variable, points, center=0, degree=5):
    """Evaluate the truncated polynomial on a NumPy grid."""
    callback = sp.lambdify(
        variable, polynomial(expression, variable, center, degree), "numpy"
    )
    return callback(np.asarray(points))


def errors(expression, variable, points, center=0, degree=5):
    """Return pointwise signed truncation errors, without claiming a bound."""
    original = sp.lambdify(variable, expression, "numpy")
    return original(np.asarray(points)) - evaluate(
        expression, variable, points, center, degree
    )
