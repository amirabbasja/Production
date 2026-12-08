"""Cauchy–Riemann equations.

Standalone mathematical Python file, topic 122 of 200.

Cauchy–Riemann equalities at a point alone do not guarantee complex differentiability.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Cauchy–Riemann equalities at a point alone do not guarantee complex differentiability.


def residuals(real_part, imaginary_part, x, y):
    """Return u_x-v_y and u_y+v_x in Cartesian coordinates."""
    return (
        sp.simplify(sp.diff(real_part, x) - sp.diff(imaginary_part, y)),
        sp.simplify(sp.diff(real_part, y) + sp.diff(imaginary_part, x)),
    )


def derivative(real_part, imaginary_part, x, y):
    """Form u_x+i*v_x where differentiability hypotheses hold."""
    return sp.simplify(sp.diff(real_part, x) + sp.I * sp.diff(imaginary_part, x))


def harmonic_residuals(real_part, imaginary_part, x, y):
    """Check the planar Laplacians of the real and imaginary components."""
    return tuple(
        sp.simplify(sp.diff(value, x, 2) + sp.diff(value, y, 2))
        for value in (real_part, imaginary_part)
    )


def conjugate(real_part, x, y):
    """Construct a harmonic conjugate locally when one exists."""
    candidate = sp.integrate(-sp.diff(real_part, y), x)
    correction_derivative = sp.simplify(sp.diff(real_part, x) - sp.diff(candidate, y))
    if correction_derivative.has(x):
        raise ValueError("The supplied function is not locally harmonic")
    return sp.simplify(candidate + sp.integrate(correction_derivative, y))


def polar_residuals(real_part, imaginary_part, radius, angle):
    """Use u_r=v_theta/r and v_r=-u_theta/r away from the origin."""
    return (
        sp.simplify(
            sp.diff(real_part, radius) - sp.diff(imaginary_part, angle) / radius
        ),
        sp.simplify(
            sp.diff(imaginary_part, radius) + sp.diff(real_part, angle) / radius
        ),
    )


def at_point(real_part, imaginary_part, x, y, point):
    """Substitute a point into the symbolic Cartesian residuals."""
    return tuple(
        value.subs({x: point[0], y: point[1]}, simultaneous=True)
        for value in residuals(real_part, imaginary_part, x, y)
    )
