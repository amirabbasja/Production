"""Stirling's approximation.

Standalone mathematical Python file, topic 81 of 200.

Asymptotic expansions are most accurate for large positive arguments.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Asymptotic expansions are most accurate for large positive arguments.


def log_factorial(n, corrections=3):
    """Approximate log(n!) with up to three asymptotic corrections."""
    n = np.asarray(n, dtype=float)
    if np.any(n <= 0) or corrections not in (0, 1, 2, 3):
        raise ValueError("Require positive n and 0..3 corrections")
    result = (n + 0.5) * np.log(n) - n + 0.5 * np.log(2 * np.pi)
    if corrections >= 1:
        result += 1 / (12 * n)
    if corrections >= 2:
        result -= 1 / (360 * n**3)
    if corrections >= 3:
        result += 1 / (1260 * n**5)
    return result


def factorial(n, corrections=3):
    """Exponentiate the logarithmic approximation when range permits."""
    return np.exp(log_factorial(n, corrections))


def robbins_bounds(n):
    """Return rigorous positive-integer lower and upper log bounds."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    leading = float(log_factorial(n, 0))
    return leading + 1 / (12 * n + 1), leading + 1 / (12 * n)


def log_binomial(n, k):
    """Approximate log binomial coefficients without forming factorials."""
    if not 0 <= k <= n or int(n) != n or int(k) != k:
        raise ValueError("Require integers 0 <= k <= n")
    if k in (0, n):
        return 0.0
    return float(log_factorial(n) - log_factorial(k) - log_factorial(n - k))


def relative_error(n, corrections=3):
    """Compare to the mathematical library's log-gamma reference."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    difference = float(log_factorial(n, corrections)) - math.lgamma(n + 1)
    return math.expm1(difference)
