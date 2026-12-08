"""Factor theorem.

Standalone mathematical Python file, topic 4 of 200.

Numerical deflation can amplify errors for repeated or clustered roots.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Numerical deflation can amplify errors for repeated or clustered roots.


def divide_factor(coefficients, root, tolerance=1e-10):
    """Remove x-root only when its remainder is sufficiently small."""
    values = list(coefficients)
    if len(values) < 2 or tolerance < 0:
        raise ValueError("Require a nonconstant polynomial and valid tolerance")
    quotient = [values[0]]
    for coefficient in values[1:-1]:
        quotient.append(coefficient + root * quotient[-1])
    remainder = values[-1] + root * quotient[-1]
    scale = sum(
        abs(c) * max(1, abs(root)) ** (len(values) - k - 1)
        for k, c in enumerate(values)
    )
    if abs(remainder) > tolerance * max(1, scale):
        raise ValueError("The supplied root does not define a factor")
    return quotient


def multiplicity(coefficients, root, tolerance=1e-10):
    """Repeatedly deflate until the candidate ceases to be a root."""
    current = list(coefficients)
    count = 0
    while len(current) > 1:
        try:
            current = divide_factor(current, root, tolerance)
        except ValueError:
            break
        count += 1
    return count, current


def from_roots(roots, leading=1):
    """Construct coefficients by multiplying linear factors."""
    result = np.asarray([leading])
    for root in roots:
        result = np.polymul(result, [1, -root])
    return np.real_if_close(result)


def factor_residual(coefficients, roots):
    """Return polynomial values at proposed roots without asserting accuracy."""
    return np.polyval(coefficients, np.asarray(roots))


def remove_roots(coefficients, roots, tolerance=1e-10):
    """Deflate a sequence of known factors in the supplied order."""
    result = list(coefficients)
    for root in roots:
        result = divide_factor(result, root, tolerance)
    return result
