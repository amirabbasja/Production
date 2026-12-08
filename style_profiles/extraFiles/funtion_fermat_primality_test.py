"""Fermat primality test.

Standalone mathematical Python file, topic 175 of 200.

Carmichael numbers can pass all coprime Fermat bases; this algorithm cannot certify primality.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Carmichael numbers can pass all coprime Fermat bases; this algorithm cannot certify
# primality.


def witness(number, base):
    """Return evidence of compositeness from a gcd or Fermat congruence."""
    if number < 2:
        return {"composite": True, "reason": "below_two"}
    common = math.gcd(number, base)
    if common != 1:
        return {
            "composite": common != number,
            "reason": "common_factor",
            "factor": common,
        }
    remainder = pow(base, number - 1, number)
    return {
        "composite": remainder != 1,
        "reason": "fermat_congruence",
        "remainder": remainder,
    }


def probable_prime(number, rounds=20, seed=None):
    """Apply random-base Fermat screening, without claiming a proof."""
    if not isinstance(number, int) or rounds < 1:
        raise ValueError("Require an integer and positive round count")
    if number in (2, 3):
        return True
    if number < 2 or number % 2 == 0:
        return False
    rng = np.random.default_rng(seed)
    # Byte sampling supports integers larger than NumPy's int64 range.
    for _ in range(rounds):
        base = random_base(number, rng)
        if witness(number, base)["composite"]:
            return False
    return True


def random_base(number, rng):
    """Sample uniformly from [2,n-2] by rejection on random bytes."""
    span = number - 3
    size = max(1, (span.bit_length() + 7) // 8)
    while True:
        candidate = int.from_bytes(rng.bytes(size), "little")
        if candidate < span:
            return candidate + 2


def scan_bases(number, bases):
    """Expose each supplied base's result for pseudoprime exploration."""
    if number < 2:
        raise ValueError("number must be at least two")
    return [{"base": base, **witness(number, base)} for base in bases]


def fermat_pseudoprime(number, base=2):
    """Recognize the congruence only; independent compositeness is not asserted."""
    return (
        number > 1
        and math.gcd(number, base) == 1
        and pow(base, number - 1, number) == 1
    )
