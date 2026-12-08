"""Sieve of Atkin.

Standalone mathematical Python file, topic 174 of 200.

This clear quadratic-loop implementation prioritizes the Atkin construction over optimized wheel sieving.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# This clear quadratic-loop implementation prioritizes the Atkin construction over
# optimized wheel sieving.


def sieve(limit):
    """Toggle quadratic-form candidates and eliminate square multiples."""
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    flags = bytearray(limit + 1)
    root = math.isqrt(limit)
    for x in range(1, root + 1):
        for y in range(1, root + 1):
            first = 4 * x * x + y * y
            if first <= limit and first % 12 in (1, 5):
                flags[first] ^= 1
            second = 3 * x * x + y * y
            if second <= limit and second % 12 == 7:
                flags[second] ^= 1
            third = 3 * x * x - y * y
            if x > y and third <= limit and third % 12 == 11:
                flags[third] ^= 1
    for value in range(5, root + 1):
        if flags[value]:
            square = value * value
            for multiple in range(square, limit + 1, square):
                flags[multiple] = 0
    if limit >= 2:
        flags[2] = 1
    if limit >= 3:
        flags[3] = 1
    return flags


def primes(limit):
    """Extract prime numbers from the full sieve flag array."""
    return [index for index, flag in enumerate(sieve(limit)) if flag]


def prime_gaps(limit):
    """Return consecutive prime pairs with their gap sizes."""
    values = primes(limit)
    return [
        (first, second, second - first) for first, second in zip(values, values[1:])
    ]


def count_in_intervals(limit, width=100):
    """Summarize prime density in consecutive fixed-width integer bins."""
    if width < 1:
        raise ValueError("width must be positive")
    flags = sieve(limit)
    return [
        (lower, min(limit, lower + width - 1), sum(flags[lower : lower + width]))
        for lower in range(0, limit + 1, width)
    ]
