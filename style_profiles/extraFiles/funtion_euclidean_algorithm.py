"""Euclidean algorithm.

Standalone mathematical Python file, topic 171 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Euclidean algorithm: keep related calculations together in this standalone file.


def gcd(first, second):
    """Compute a nonnegative greatest common divisor by repeated remainder."""
    if not isinstance(first, int) or not isinstance(second, int):
        raise ValueError("Inputs must be integers")
    first, second = abs(first), abs(second)
    while second:
        first, second = second, first % second
    return first


def trace(first, second):
    """Record quotient, remainder and current divisors at every step."""
    first, second = abs(int(first)), abs(int(second))
    history = []
    while second:
        quotient, remainder = divmod(first, second)
        history.append(
            {
                "dividend": first,
                "divisor": second,
                "quotient": quotient,
                "remainder": remainder,
            }
        )
        first, second = second, remainder
    return {"gcd": first, "steps": history}


def lcm(first, second):
    """Compute the least common multiple, with lcm(0,x)=0."""
    common = gcd(first, second)
    return 0 if common == 0 else abs((first // common) * second)


def gcd_many(values):
    """Fold the gcd over a finite iterable; the empty result is zero."""
    result = 0
    for value in values:
        result = gcd(result, value)
    return result


def reduce_ratio(numerator, denominator):
    """Return coprime numerator and positive denominator."""
    if denominator == 0:
        raise ZeroDivisionError("A ratio requires a nonzero denominator")
    common = gcd(numerator, denominator)
    sign = -1 if denominator < 0 else 1
    return sign * numerator // common, abs(denominator) // common


def coprime(first, second):
    """Recognize integer pairs with no common positive divisor above one."""
    return gcd(first, second) == 1
