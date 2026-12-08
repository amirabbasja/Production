"""Beta function.

Standalone mathematical Python file, topic 67 of 200.

The real integral representation requires a,b > 0.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import special, integrate

# The real integral representation requires a,b > 0.


def evaluate(a, b):
    """Evaluate the Euler beta integral for positive real parameters."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Both shape parameters must be positive")
    return special.beta(a, b)


def log_value(a, b):
    """Avoid underflow by computing the logarithm directly."""
    if np.any(np.asarray(a) <= 0) or np.any(np.asarray(b) <= 0):
        raise ValueError("Both shape parameters must be positive")
    return special.betaln(a, b)


def gradient(a, b):
    """Differentiate with respect to each shape parameter."""
    value = evaluate(a, b)
    common = special.digamma(np.asarray(a) + np.asarray(b))
    return value * (special.digamma(a) - common), value * (special.digamma(b) - common)


def incomplete(a, b, x, regularized=True):
    """Integrate from zero to x, optionally normalizing by B(a,b)."""
    evaluate(a, b)
    if np.any(np.asarray(x) < 0) or np.any(np.asarray(x) > 1):
        raise ValueError("x must belong to [0,1]")
    result = special.betainc(a, b, x)
    return result if regularized else result * special.beta(a, b)


def inverse_regularized(a, b, probability):
    """Invert the regularized incomplete beta function."""
    evaluate(a, b)
    if np.any(np.asarray(probability) < 0) or np.any(np.asarray(probability) > 1):
        raise ValueError("Probabilities must belong to [0,1]")
    return special.betaincinv(a, b, probability)


def integral_value(a, b, tolerance=1e-10):
    """Compute an independent adaptive integral with its error estimate."""
    evaluate(a, b)
    return integrate.quad(
        lambda t: t ** (a - 1) * (1 - t) ** (b - 1), 0, 1, epsabs=tolerance
    )
