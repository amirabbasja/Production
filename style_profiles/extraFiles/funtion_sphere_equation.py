"""Sphere equation.

Standalone mathematical Python file, topic 40 of 200.

The zero level set is a sphere centered at (h,k,l), with r positive.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# The zero level set is a sphere centered at (h,k,l), with r positive.


def expression():
    """Build the exact symbolic expression, without floating-point rounding."""
    x, y, z, h, k, l, r = sp.symbols("x y z h k l r")
    return (x - h) ** 2 + (y - k) ** 2 + (z - l) ** 2 - r**2


def variables():
    """Return the arguments in the documented evaluation order."""
    return sp.symbols("x y z h k l r", seq=True)


def evaluate(x, y, z, h, k, l, r):
    """Evaluate on scalars or broadcast-compatible NumPy arrays.

    Arrays follow NumPy broadcasting. Real-domain restrictions described
    above remain the responsibility of the caller.
    """
    evaluator = sp.lambdify(variables(), expression(), modules="numpy")
    return evaluator(x, y, z, h, k, l, r)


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
