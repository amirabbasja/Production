"""Sieve of Eratosthenes.

Standalone mathematical Python file, topic 173 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Sieve of Eratosthenes: keep related calculations together in this standalone file.


def primes(limit):
    """Return every prime not exceeding an inclusive nonnegative limit."""
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    flags = bytearray([1]) * (limit + 1)
    flags[: min(2, len(flags))] = bytes(min(2, len(flags)))
    for candidate in range(2, math.isqrt(limit) + 1):
        if flags[candidate]:
            start = candidate * candidate
            flags[start : limit + 1 : candidate] = bytes(
                (limit - start) // candidate + 1
            )
    return [number for number in range(2, limit + 1) if flags[number]]


def segmented(lower, upper):
    """Sieve a closed interval with memory proportional to its length."""
    if not isinstance(lower, int) or not isinstance(upper, int) or lower > upper:
        raise ValueError("Require integer bounds lower <= upper")
    if upper < 2:
        return []
    lower = max(lower, 2)
    flags = bytearray([1]) * (upper - lower + 1)
    for prime in primes(math.isqrt(upper)):
        start = max(prime * prime, ((lower + prime - 1) // prime) * prime)
        if start <= upper:
            flags[start - lower :: prime] = bytes((upper - start) // prime + 1)
    return [lower + index for index, value in enumerate(flags) if value]


def smallest_prime_factors(limit):
    """Build a reusable factorization lookup table."""
    if limit < 1:
        raise ValueError("limit must be positive")
    factors = list(range(limit + 1))
    for candidate in range(2, math.isqrt(limit) + 1):
        if factors[candidate] == candidate:
            for multiple in range(candidate * candidate, limit + 1, candidate):
                if factors[multiple] == multiple:
                    factors[multiple] = candidate
    return factors


def prime_count(limit):
    """Return pi(limit), the number of primes up to limit."""
    return len(primes(limit))
