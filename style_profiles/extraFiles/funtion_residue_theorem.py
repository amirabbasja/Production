"""Residue theorem.

Standalone mathematical Python file, topic 124 of 200.

No pole may lie on the contour; every enclosed singularity must be included.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# No pole may lie on the contour; every enclosed singularity must be included.


def residue(expression, variable, pole):
    """Compute the exact Laurent coefficient of (z-pole)^(-1)."""
    return sp.residue(expression, variable, pole)


def simple_pole(numerator, denominator, variable, pole):
    """Use g(a)/h'(a) for a verified simple zero of h."""
    if sp.simplify(denominator.subs(variable, pole)) != 0:
        raise ValueError("The denominator does not vanish at this point")
    derivative = sp.diff(denominator, variable).subs(variable, pole)
    if sp.simplify(derivative) == 0:
        raise ValueError("The denominator zero is not simple")
    return sp.simplify(numerator.subs(variable, pole) / derivative)


def higher_order(expression, variable, pole, order):
    """Differentiate the analytic part for a pole of known positive order."""
    if order < 1:
        raise ValueError("Pole order must be positive")
    analytic = sp.cancel((variable - pole) ** order * expression)
    return sp.limit(
        sp.diff(analytic, variable, order - 1), variable, pole
    ) / sp.factorial(order - 1)


def contour_value(expression, variable, poles, winding_numbers=None):
    """Sum residues with explicitly supplied integer winding numbers."""
    poles = list(poles)
    windings = [1] * len(poles) if winding_numbers is None else list(winding_numbers)
    if len(windings) != len(poles) or any(int(w) != w for w in windings):
        raise ValueError("Supply one integer winding number per pole")
    return sp.simplify(
        2
        * sp.pi
        * sp.I
        * sum(w * residue(expression, variable, p) for p, w in zip(poles, windings))
    )


def rational_poles(expression, variable):
    """Find finite poles after canceling removable rational factors."""
    denominator = sp.denom(sp.cancel(expression))
    return sp.roots(denominator, variable)


def laurent_series(expression, variable, pole=0, order=5):
    """Expose local terms, including principal parts and the residue."""
    return sp.series(expression, variable, pole, order)
