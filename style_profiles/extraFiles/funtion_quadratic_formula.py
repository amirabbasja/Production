"""Quadratic formula.

Standalone mathematical Python file, topic 1 of 200.

Real coefficients are assumed by the stable real-root branch.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Real coefficients are assumed by the stable real-root branch.


def roots(a, b, c):
    """Return both roots, using a cancellation-resistant real branch."""
    if a == 0:
        raise ValueError("The leading coefficient must be nonzero")
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        radical = complex(discriminant) ** 0.5
        return ((-b + radical) / (2 * a), (-b - radical) / (2 * a))
    radical = math.sqrt(discriminant)
    # Recover the second root from the product, avoiding subtraction loss.
    q = -0.5 * (b + math.copysign(radical, b))
    if q == 0:
        return (0.0, 0.0)
    return (q / a, c / q)


def discriminant(a, b, c):
    """Classify real versus conjugate roots by the sign of this value."""
    return b * b - 4 * a * c


def vertex(a, b, c):
    """Return the extremum of a real quadratic."""
    if a == 0:
        raise ValueError("A line has no quadratic vertex")
    x = -b / (2 * a)
    return x, (a * x + b) * x + c


def evaluate(a, b, c, x):
    """Use Horner evaluation on scalar or array inputs."""
    x = np.asarray(x)
    return (a * x + b) * x + c


def factorized(a, b, c, x):
    """Evaluate through the computed roots for studying conditioning."""
    first, second = roots(a, b, c)
    return a * (np.asarray(x) - first) * (np.asarray(x) - second)


def root_condition(a, b, c):
    """Return reciprocal derivative magnitudes at the two roots.

    Repeated roots have infinite absolute sensitivity to a constant-term
    perturbation. This is a local measure, not a relative error bound.
    """
    return tuple(
        math.inf if abs(2 * a * r + b) == 0 else 1 / abs(2 * a * r + b)
        for r in roots(a, b, c)
    )
