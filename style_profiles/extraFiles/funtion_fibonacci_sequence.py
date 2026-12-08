"""Fibonacci sequence.

Standalone mathematical Python file, topic 77 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Fibonacci sequence: keep related calculations together in this standalone file.


def pair(n):
    """Return (F_n,F_(n+1)) in logarithmic recursion depth."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if n == 0:
        return 0, 1
    a, b = pair(n // 2)
    # Doubling identities avoid building all intermediate terms.
    c = a * (2 * b - a)
    d = a * a + b * b
    return (d, c + d) if n % 2 else (c, d)


def fibonacci(n):
    """Support negative indices through F_-n=(-1)^(n+1) F_n."""
    if not isinstance(n, int):
        raise ValueError("Index must be an integer")
    return pair(n)[0] if n >= 0 else (-1) ** (-n + 1) * pair(-n)[0]


def sequence(count):
    """Generate an exact prefix without recursion."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    a, b = 0, 1
    result = []
    for _ in range(count):
        result.append(a)
        a, b = b, a + b
    return result


def modular(n, modulus):
    """Use modular matrix exponentiation for very large indices."""
    if n < 0 or modulus < 1:
        raise ValueError("Require n >= 0 and modulus >= 1")
    result = (1, 0, 0, 1)
    base = (1, 1, 1, 0)

    def multiply(a, b):
        return tuple(
            sum(a[2 * i + k] * b[2 * k + j] for k in range(2)) % modulus
            for i in range(2)
            for j in range(2)
        )

    while n:
        if n & 1:
            result = multiply(result, base)
        base = multiply(base, base)
        n //= 2
    return result[1]


def prefix_sum(n):
    """Sum F_0 through F_n using the shifted Fibonacci identity."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    return fibonacci(n + 2) - 1
