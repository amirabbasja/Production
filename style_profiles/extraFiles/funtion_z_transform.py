"""Z-transform.

Standalone mathematical Python file, topic 111 of 200.

Infinite Z-transforms require a region of convergence; it cannot be inferred from a rational expression alone.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# Infinite Z-transforms require a region of convergence; it cannot be inferred from a
# rational expression alone.


def unilateral(sequence, index, variable):
    """Construct sum(sequence[n]*z**(-n), n=0..infinity)."""
    return sp.summation(sequence * variable ** (-index), (index, 0, sp.oo))


def bilateral(sequence, index, variable):
    """Construct the two-sided Z-transform without assuming a region of convergence."""
    return sp.summation(sequence * variable ** (-index), (index, -sp.oo, sp.oo))


def finite(samples, variable):
    """Transform a finite causal sequence into a Laurent polynomial."""
    return sp.Add(
        *(sp.sympify(value) * variable ** (-n) for n, value in enumerate(samples))
    )


def evaluate(samples, points):
    """Evaluate a finite transform on arbitrary nonzero complex z values."""
    points = np.asarray(points, dtype=complex)
    if np.any(points == 0):
        raise ValueError("Negative powers require nonzero z")
    result = np.zeros_like(points)
    for sample in reversed(list(samples)):
        result = result / points + sample
    return result


def frequency_response(samples, angular_frequencies):
    """Restrict the finite Z-transform to the complex unit circle."""
    return evaluate(samples, np.exp(1j * np.asarray(angular_frequencies)))


def coefficients(transformed, variable, count):
    """Recover initial causal samples by expanding in w=1/z near zero."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    w = sp.Dummy("w")
    expanded = (
        sp.series(transformed.subs(variable, 1 / w), w, 0, count).removeO().expand()
    )
    return [expanded.coeff(w, n) for n in range(count)]


def delay(transformed, variable, samples):
    """Apply a nonnegative causal delay to a transform."""
    if samples < 0:
        raise ValueError("Delay must be nonnegative")
    return variable ** (-samples) * transformed
