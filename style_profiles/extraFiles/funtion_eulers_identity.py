"""Euler's identity.

Standalone mathematical Python file, topic 84 of 200.

Exact symbolic cancellation and finite-precision evaluation have different numerical behavior.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# Exact symbolic cancellation and finite-precision evaluation have different numerical
# behavior.


def exact_identity():
    """Return the exact symbolic value exp(i*pi)+1."""
    return sp.simplify(sp.exp(sp.I * sp.pi) + 1)


def numerical_residual(dtype=np.complex128):
    """Expose the small floating-point residual of the identity."""
    return np.exp(dtype(1j * np.pi)) + 1


def roots_of_unity(order):
    """Generalize the identity to all order-th roots of one."""
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    return np.exp(2j * np.pi * np.arange(order) / order)


def exact_roots(order):
    """Return exact symbolic roots without decimal approximation."""
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    return [sp.exp(2 * sp.pi * sp.I * k / order) for k in range(order)]


def unit_circle(angle):
    """Evaluate Euler's parameterization of the unit circle."""
    angle = np.asarray(angle, dtype=float)
    return np.cos(angle) + 1j * np.sin(angle)


def regular_polygon(order, radius=1, phase=0):
    """Return complex vertices of a regular polygon."""
    if order < 3 or radius <= 0:
        raise ValueError(
            "A polygon requires at least three vertices and positive radius"
        )
    return radius * np.exp(1j * phase) * roots_of_unity(order)


def partial_exponential(terms=20):
    """Approximate exp(i*pi)+1 from its Taylor recurrence."""
    if terms < 1:
        raise ValueError("terms must be positive")
    term, result = 1 + 0j, 1 + 0j
    for k in range(1, terms):
        term *= 1j * np.pi / k
        result += term
    return result + 1
