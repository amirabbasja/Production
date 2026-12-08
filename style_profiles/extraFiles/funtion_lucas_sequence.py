"""Lucas sequence.

Standalone mathematical Python file, topic 78 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Lucas sequence: keep related calculations together in this standalone file.


def lucas(n):
    """Compute L_n for the classical sequence L_0=2,L_1=1."""
    if not isinstance(n, int):
        raise ValueError("Index must be an integer")
    if n < 0:
        return (-1) ** (-n) * lucas(-n)
    # Raise the Fibonacci companion matrix using exact Python integers.
    result = np.eye(2, dtype=object)
    base = np.array([[1, 1], [1, 0]], dtype=object)
    power = n
    while power:
        if power & 1:
            result = result @ base
        base = base @ base
        power //= 2
    return int(result[0, 0] + result[1, 1])


def generalized(count, p=1, q=-1):
    """Return U and V sequences for X_n=p X_(n-1)-q X_(n-2)."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    u, v = [0, 1], [2, p]
    for _ in range(2, count):
        u.append(p * u[-1] - q * u[-2])
        v.append(p * v[-1] - q * v[-2])
    return u[:count], v[:count]


def sequence(count):
    """Return a classical Lucas prefix with exact integer entries."""
    return generalized(count)[1]


def characteristic_roots(p=1, q=-1):
    """Return roots of the recurrence's characteristic polynomial."""
    radical = complex(p * p - 4 * q) ** 0.5
    return (p + radical) / 2, (p - radical) / 2


def identity_difference(n):
    """Evaluate L_n²-5F_n², which equals 4(-1)^n."""
    if n < 0:
        raise ValueError("Use nonnegative indices")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return lucas(n) ** 2 - 5 * a * a
