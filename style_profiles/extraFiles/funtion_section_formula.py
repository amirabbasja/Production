"""Section formula.

Standalone mathematical Python file, topic 33 of 200.

The internal ratio is m:n with m,n positive; m+n must be nonzero.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# The internal ratio is m:n with m,n positive; m+n must be nonzero.


def expression():
    """Build the exact symbolic expression, without floating-point rounding."""
    x1, y1, x2, y2, m, n = sp.symbols("x1 y1 x2 y2 m n")
    return sp.Matrix([(n * x1 + m * x2) / (m + n), (n * y1 + m * y2) / (m + n)])


def variables():
    """Return the arguments in the documented evaluation order."""
    return sp.symbols("x1 y1 x2 y2 m n", seq=True)


def evaluate(x1, y1, x2, y2, m, n):
    """Evaluate on scalars or broadcast-compatible NumPy arrays.

    Arrays follow NumPy broadcasting. Real-domain restrictions described
    above remain the responsibility of the caller.
    """
    evaluator = sp.lambdify(variables(), expression(), modules="numpy")
    return evaluator(x1, y1, x2, y2, m, n)


def exact_value(**values):
    """Substitute exact integers or rationals and simplify the result."""
    known = {str(symbol): symbol for symbol in variables()}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    substitutions = {known[key]: sp.sympify(value) for key, value in values.items()}
    return sp.simplify(expression().subs(substitutions, simultaneous=True))


def sensitivity(parameter):
    """Differentiate with respect to one of the formula's parameters."""
    known = {str(symbol): symbol for symbol in variables()}
    if parameter not in known:
        raise ValueError(f"Expected one of {tuple(known)}")
    return sp.simplify(sp.diff(expression(), known[parameter]))


def gradient():
    """Return all first partial derivatives in parameter order."""
    return expression().jacobian(variables())


def hessian():
    """Return the symbolic matrix of second partial derivatives."""
    return [sp.hessian(component, variables()) for component in expression()]


def solve_for(parameter, target=0, **known_values):
    """Solve the expression equal to a target after exact substitution.

    Solutions can be complex or conditional; inspect the returned symbolic
    values before selecting a root for a particular application.
    """
    known = {str(symbol): symbol for symbol in variables()}
    if parameter not in known or parameter in known_values:
        raise ValueError("Choose an unknown parameter to solve for")
    value = sp.Matrix(exact_value(**known_values))
    target = sp.ones(len(value), 1) * sp.sympify(target)
    return sp.solve(list(value - target), known[parameter])


def latex():
    """Export the formula for a mathematical document or notebook."""
    return sp.latex(expression())
