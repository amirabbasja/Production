"""Vieta's formulas.

Standalone mathematical Python file, topic 5 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Vieta's formulas: keep related calculations together in this standalone file.


def elementary_symmetric(roots):
    """Compute all elementary symmetric sums in quadratic time."""
    roots = list(roots)
    sums = [1] + [0] * len(roots)
    for position, root in enumerate(roots):
        # Descend so each root contributes at most once per product.
        for degree in range(position + 1, 0, -1):
            sums[degree] += root * sums[degree - 1]
    return sums


def coefficients_from_roots(roots, leading=1):
    """Convert symmetric sums to descending polynomial coefficients."""
    if leading == 0:
        raise ValueError("Leading coefficient must be nonzero")
    return [
        leading * (-1) ** k * value
        for k, value in enumerate(elementary_symmetric(roots))
    ]


def symmetric_from_coefficients(coefficients):
    """Recover symmetric root sums without computing the roots."""
    values = list(coefficients)
    if not values or values[0] == 0:
        raise ValueError("Supply coefficients with a nonzero leading term")
    return [(-1) ** k * value / values[0] for k, value in enumerate(values)]


def root_sum(coefficients):
    """Return the sum of roots, counted with multiplicity."""
    return symmetric_from_coefficients(coefficients)[1]


def root_product(coefficients):
    """Return the product of roots, counted with multiplicity."""
    return symmetric_from_coefficients(coefficients)[-1]


def power_sums(roots, highest=5):
    """Compute power sums useful alongside Newton's identities."""
    if highest < 0:
        raise ValueError("highest must be nonnegative")
    roots = list(roots)
    return [sum(root**k for root in roots) for k in range(1, highest + 1)]
