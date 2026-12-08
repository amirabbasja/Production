"""Hyperbola equation.

Standalone mathematical Python file, topic 38 of 200.

The zero level set has horizontal transverse axis; a,b are positive.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# The zero level set has horizontal transverse axis; a,b are positive.


def expression():
    """Build the exact symbolic expression, without floating-point rounding."""
    x, y, h, k, a, b = sp.symbols("x y h k a b")
    return (x - h) ** 2 / a**2 - (y - k) ** 2 / b**2 - 1


def variables():
    """Return the arguments in the documented evaluation order."""
    return sp.symbols("x y h k a b", seq=True)


def evaluate(x, y, h, k, a, b):
    """Evaluate on scalars or broadcast-compatible NumPy arrays.

    Arrays follow NumPy broadcasting. Real-domain restrictions described
    above remain the responsibility of the caller.
    """
    evaluator = sp.lambdify(variables(), expression(), modules="numpy")
    return evaluator(x, y, h, k, a, b)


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
    return sp.Matrix([sp.diff(expression(), symbol) for symbol in variables()])


def hessian():
    """Return the symbolic matrix of second partial derivatives."""
    return sp.hessian(expression(), variables())


def solve_for(parameter, target=0, **known_values):
    """Solve the expression equal to a target after exact substitution.

    Solutions can be complex or conditional; inspect the returned symbolic
    values before selecting a root for a particular application.
    """
    known = {str(symbol): symbol for symbol in variables()}
    if parameter not in known or parameter in known_values:
        raise ValueError("Choose an unknown parameter to solve for")
    return sp.solve(exact_value(**known_values) - sp.sympify(target), known[parameter])


def latex():
    """Export the formula for a mathematical document or notebook."""
    return sp.latex(expression())
