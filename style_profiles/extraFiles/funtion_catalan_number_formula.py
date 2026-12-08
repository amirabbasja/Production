"""Catalan number formula.

Standalone mathematical Python file, topic 79 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Catalan number formula: keep related calculations together in this standalone file.


def catalan(n):
    """Count balanced parenthesis words with n pairs, exactly."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    return math.comb(2 * n, n) // (n + 1)


def sequence(count):
    """Use an integer recurrence instead of repeated binomial calls."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    current = 1
    result = []
    for n in range(count):
        result.append(current)
        current = current * 2 * (2 * n + 1) // (n + 2)
    return result


def convolution(n):
    """Evaluate the binary-tree decomposition of C_(n+1)."""
    values = sequence(n + 1)
    return sum(values[k] * values[n - k] for k in range(n + 1))


def balanced_words(pairs):
    """Yield all balanced parenthesis strings; output grows exponentially."""
    if pairs < 0:
        raise ValueError("pairs must be nonnegative")

    def visit(prefix, opened, closed):
        if closed == pairs:
            yield prefix
            return
        if opened < pairs:
            yield from visit(prefix + "(", opened + 1, closed)
        if closed < opened:
            yield from visit(prefix + ")", opened, closed + 1)

    yield from visit("", 0, 0)


def log_asymptotic(n):
    """Return the logarithm of the leading large-n approximation."""
    if n <= 0:
        raise ValueError("The asymptotic expression requires positive n")
    return n * math.log(4) - 1.5 * math.log(n) - 0.5 * math.log(math.pi)
