"""Pollard's rho algorithm.

Standalone mathematical Python file, topic 178 of 200.

A failed work budget is not evidence of primality. SymPy is used only by full recursive factorization.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# A failed work budget is not evidence of primality. SymPy is used only by full
# recursive factorization.


def find_factor(number, seed=None, attempts=20, iterations=100000):
    """Find a nontrivial factor using Floyd cycle detection and restarts."""
    if not isinstance(number, int) or number < 2 or attempts < 1 or iterations < 1:
        raise ValueError("Require integer n>=2 and positive work budgets")
    if number % 2 == 0:
        return 2
    rng = np.random.default_rng(seed)
    size = (number.bit_length() + 7) // 8

    def draw():
        while True:
            value = int.from_bytes(rng.bytes(size), "little")
            if 1 <= value < number:
                return value

    for _ in range(attempts):
        constant, x = draw(), draw()
        y = x
        for _ in range(iterations):
            x = (x * x + constant) % number
            y = (y * y + constant) % number
            y = (y * y + constant) % number
            divisor = math.gcd(abs(x - y), number)
            if 1 < divisor < number:
                return divisor
            if divisor == number:
                break
    raise ArithmeticError("No factor found within the supplied work budget")


def factorize(number, seed=None):
    """Recursively factor an integer using SymPy primality certificates."""
    from sympy import isprime

    if not isinstance(number, int) or number < 1:
        raise ValueError("Require a positive integer")
    pending, factors = [number], []
    while pending:
        candidate = pending.pop()
        if candidate == 1:
            continue
        if isprime(candidate):
            factors.append(candidate)
        else:
            divisor = find_factor(candidate, seed=seed)
            pending.extend((divisor, candidate // divisor))
    return sorted(factors)


def factor_counts(number, seed=None):
    """Return the prime factorization as a prime-to-exponent mapping."""
    counts = {}
    for prime in factorize(number, seed):
        counts[prime] = counts.get(prime, 0) + 1
    return counts
