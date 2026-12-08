"""Binomial theorem.

Standalone mathematical Python file, topic 2 of 200.

The generalized series is truncated; finite integer expansions are exact.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The generalized series is truncated; finite integer expansions are exact.


def coefficients(n):
    """Return exact integer coefficients for (a + b)**n."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    return [math.comb(n, k) for k in range(n + 1)]


def terms(a, b, n):
    """Keep individual terms available for inspecting cancellation."""
    return [
        coefficient * a ** (n - k) * b**k
        for k, coefficient in enumerate(coefficients(n))
    ]


def expand(a, b, n):
    """Evaluate the finite expansion with exact arithmetic where possible."""
    return sum(terms(a, b, n))


def pascal_triangle(rows):
    """Construct successive rows by addition instead of factorials."""
    if rows < 0:
        raise ValueError("rows must be nonnegative")
    triangle = []
    current = [1]
    for _ in range(rows):
        triangle.append(current)
        current = (
            [1] + [current[k] + current[k + 1] for k in range(len(current) - 1)] + [1]
        )
    return triangle


def generalized_coefficients(alpha, count):
    """Generate coefficients for the local generalized binomial series."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    result = []
    value = 1
    for k in range(count):
        result.append(value)
        value *= (alpha - k) / (k + 1)
    return result


def generalized_sum(alpha, x, count=30):
    """Approximate (1+x)**alpha inside |x| < 1."""
    if np.any(np.abs(x) >= 1):
        raise ValueError("Use the interior of the convergence interval")
    return np.polynomial.polynomial.polyval(x, generalized_coefficients(alpha, count))
