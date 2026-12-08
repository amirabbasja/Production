"""Extended Euclidean algorithm.

Standalone mathematical Python file, topic 172 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Extended Euclidean algorithm: keep related calculations together in this standalone
# file.


def extended_gcd(first, second):
    """Return g,x,y satisfying first*x+second*y=g>=0."""
    if not isinstance(first, int) or not isinstance(second, int):
        raise ValueError("Inputs must be integers")
    old_r, r = first, second
    old_s, s, old_t, t = 1, 0, 0, 1
    while r:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_s, s = s, old_s - quotient * s
        old_t, t = t, old_t - quotient * t
    sign = -1 if old_r < 0 else 1
    return sign * old_r, sign * old_s, sign * old_t


def modular_inverse(value, modulus):
    """Return an inverse only for units modulo an integer greater than one."""
    if modulus <= 1:
        raise ValueError("modulus must exceed one")
    common, inverse, _ = extended_gcd(value, modulus)
    if common != 1:
        raise ValueError("No modular inverse exists")
    return inverse % modulus


def diophantine(first, second, target):
    """Return one solution and a direction for all integer solutions."""
    common, x, y = extended_gcd(first, second)
    if common == 0:
        if target == 0:
            return {"particular": (0, 0), "directions": ((1, 0), (0, 1))}
        raise ValueError("The zero equation cannot equal a nonzero target")
    if target % common:
        raise ValueError("The gcd does not divide the target")
    return {
        "particular": (x * (target // common), y * (target // common)),
        "directions": ((second // common, -first // common),),
    }


def linear_congruence(value, target, modulus):
    """Solve value*x=target modulo modulus and return every residue solution."""
    if modulus <= 0:
        raise ValueError("modulus must be positive")
    common, x, _ = extended_gcd(value, modulus)
    if target % common:
        return []
    reduced = modulus // common
    start = (x * (target // common)) % reduced
    return [start + k * reduced for k in range(common)]
