"""Miller–Rabin primality test.

Standalone mathematical Python file, topic 176 of 200.

The random-base error guarantee assumes an odd composite and independently sampled bases.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The random-base error guarantee assumes an odd composite and independently sampled
# bases.


def decompose(number):
    """Write number-1 as 2**s*d with d odd."""
    if number < 3 or number % 2 == 0:
        raise ValueError("Require an odd integer at least three")
    s, d = 0, number - 1
    while d % 2 == 0:
        s, d = s + 1, d // 2
    return s, d


def strong_witness(number, base):
    """Return True if the base proves the odd candidate composite."""
    s, d = decompose(number)
    base %= number
    if base in (0, 1):
        return False
    value = pow(base, d, number)
    if value in (1, number - 1):
        return False
    for _ in range(s - 1):
        value = value * value % number
        if value == number - 1:
            return False
    return True


def probable_prime(number, rounds=20, seed=None):
    """Use deterministic bases below 2**64 and random bases above it."""
    if not isinstance(number, int) or rounds < 1:
        raise ValueError("Require an integer candidate and positive round count")
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if number in small:
        return True
    if number < 2 or any(number % p == 0 for p in small):
        return False
    if number < 2**64:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    else:
        rng = np.random.default_rng(seed)
        size = (number.bit_length() + 7) // 8
        bases = []
        while len(bases) < rounds:
            candidate = int.from_bytes(rng.bytes(size), "little")
            if 2 <= candidate <= number - 2:
                bases.append(candidate)
    return not any(strong_witness(number, base) for base in bases)


def error_bound(rounds):
    """Bound false acceptance for independent uniform random bases."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    return 4.0 ** (-rounds)
