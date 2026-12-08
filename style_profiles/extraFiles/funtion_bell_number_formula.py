"""Bell number formula.

Standalone mathematical Python file, topic 80 of 200.

Bell-triangle values are exact; Dobinski summation uses floating-point arithmetic.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Bell-triangle values are exact; Dobinski summation uses floating-point arithmetic.


def bell_triangle(rows):
    """Construct the Bell triangle using exact additions."""
    if rows < 0:
        raise ValueError("rows must be nonnegative")
    triangle = []
    row = [1]
    for _ in range(rows):
        triangle.append(row)
        following = [row[-1]]
        for value in row:
            following.append(following[-1] + value)
        row = following
    return triangle


def bell(n):
    """Return the number of partitions of an n-element labeled set."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    return bell_triangle(n + 1)[-1][0]


def stirling_row(n):
    """Return S(n,k), the partition counts for exactly k blocks."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    row = [1]
    for degree in range(1, n + 1):
        following = [0] * (degree + 1)
        for k in range(1, degree + 1):
            following[k] = row[k - 1] + (k * row[k] if k < len(row) else 0)
        row = following
    return row


def touchard(n, x):
    """Evaluate the partition polynomial whose value at one is B_n."""
    return sum(value * x**k for k, value in enumerate(stirling_row(n)))


def dobinski(n, terms=100):
    """Approximate B_n by a truncated Dobinski sum."""
    if n < 0 or terms < 1:
        raise ValueError("Require n >= 0 and terms >= 1")
    return math.fsum(k**n / math.factorial(k) for k in range(terms)) / math.e
