"""Möbius inversion formula.

Standalone mathematical Python file, topic 184 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Möbius inversion formula: keep related calculations together in this standalone file.


def mobius(number):
    """Return mu(n): zero for square factors, otherwise alternating by prime count."""
    if not isinstance(number, int) or number < 1:
        raise ValueError("Require a positive integer")
    sign, remainder, divisor = 1, number, 2
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            remainder //= divisor
            sign = -sign
            if remainder % divisor == 0:
                return 0
        divisor += 1
    return -sign if remainder > 1 else sign


def divisors(number):
    """Enumerate positive divisors in sorted order."""
    if number < 1:
        raise ValueError("Require a positive integer")
    small, large = [], []
    for divisor in range(1, math.isqrt(number) + 1):
        if number % divisor == 0:
            small.append(divisor)
            if divisor * divisor != number:
                large.append(number // divisor)
    return small + large[::-1]


def divisor_sum(function, number):
    """Apply the forward divisor-sum transform F(n)=sum_(d|n) f(d)."""
    return sum(function(divisor) for divisor in divisors(number))


def invert(transformed, number):
    """Recover f(n)=sum_(d|n) mu(d)F(n/d)."""
    return sum(
        mobius(divisor) * transformed(number // divisor) for divisor in divisors(number)
    )


def dirichlet_convolution(first, second, number):
    """Compute (f*g)(n) through divisor pairs."""
    return sum(
        first(divisor) * second(number // divisor) for divisor in divisors(number)
    )


def invert_prefix(values):
    """Invert values indexed from n=1, using a divisor-subtraction sieve."""
    values = list(values)
    result = values.copy()
    for index in range(len(values)):
        divisor = index + 1
        for multiple in range(2 * divisor, len(values) + 1, divisor):
            result[multiple - 1] -= result[index]
    return result
