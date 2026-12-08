"""Euler's totient theorem.

Standalone mathematical Python file, topic 182 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Euler's totient theorem: keep related calculations together in this standalone file.


def totient(number):
    """Count integers in [1,n] coprime to n through its distinct prime factors."""
    if not isinstance(number, int) or number < 1:
        raise ValueError("Require a positive integer")
    result, remainder, divisor = number, number, 2
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            result -= result // divisor
            while remainder % divisor == 0:
                remainder //= divisor
        divisor += 1
    if remainder > 1:
        result -= result // remainder
    return result


def theorem_residue(value, modulus):
    """Return a^phi(n) mod n for a unit a modulo n."""
    if modulus < 2 or math.gcd(value, modulus) != 1:
        raise ValueError("Require modulus >= 2 and a coprime base")
    return pow(value, totient(modulus), modulus)


def reduced_power(value, exponent, modulus):
    """Reduce an integer exponent only when the base is invertible."""
    if modulus < 2 or math.gcd(value, modulus) != 1:
        raise ValueError("Euler exponent reduction requires a unit")
    return pow(value, exponent % totient(modulus), modulus)


def inverse(value, modulus):
    """Obtain an inverse from Euler's theorem."""
    if modulus < 2 or math.gcd(value, modulus) != 1:
        raise ValueError("The base has no inverse for this modulus")
    return pow(value, totient(modulus) - 1, modulus)


def totient_sieve(limit):
    """Compute phi for all positive integers through an inclusive limit."""
    if limit < 1:
        raise ValueError("limit must be positive")
    values = list(range(limit + 1))
    for prime in range(2, limit + 1):
        if values[prime] == prime:
            for multiple in range(prime, limit + 1, prime):
                values[multiple] -= values[multiple] // prime
    return values


def units(modulus):
    """Enumerate the multiplicative unit group for a small modulus."""
    if modulus < 2:
        raise ValueError("modulus must exceed one")
    return [value for value in range(1, modulus) if math.gcd(value, modulus) == 1]
