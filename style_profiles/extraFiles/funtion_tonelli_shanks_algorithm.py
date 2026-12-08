"""Tonelli–Shanks algorithm.

Standalone mathematical Python file, topic 179 of 200.

Tonelli–Shanks applies to prime moduli; it does not solve arbitrary composite-modulus square roots.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Tonelli–Shanks applies to prime moduli; it does not solve arbitrary composite-modulus
# square roots.


def legendre_symbol(value, prime):
    """Return 0,1 or -1 for an odd prime modulus."""
    if prime < 3 or prime % 2 == 0:
        raise ValueError("Require an odd prime modulus")
    residue = pow(value % prime, (prime - 1) // 2, prime)
    return -1 if residue == prime - 1 else residue


def square_root(value, prime):
    """Return one modular square root after validating the prime modulus."""
    from sympy import isprime

    if not isinstance(prime, int) or not isprime(prime):
        raise ValueError("Modulus must be prime")
    value %= prime
    if value == 0 or prime == 2:
        return value
    if legendre_symbol(value, prime) != 1:
        raise ValueError("The value is a quadratic nonresidue")
    if prime % 4 == 3:
        return pow(value, (prime + 1) // 4, prime)
    q, s = prime - 1, 0
    while q % 2 == 0:
        q, s = q // 2, s + 1
    nonresidue = 2
    while legendre_symbol(nonresidue, prime) != -1:
        nonresidue += 1
    c = pow(nonresidue, q, prime)
    x, t, m = pow(value, (q + 1) // 2, prime), pow(value, q, prime), s
    while t != 1:
        i, squared = 1, t * t % prime
        while squared != 1 and i < m:
            squared = squared * squared % prime
            i += 1
        if i == m:
            raise ArithmeticError("No power-of-two order reduction was found")
        b = pow(c, 1 << (m - i - 1), prime)
        x = x * b % prime
        t = t * b * b % prime
        c, m = b * b % prime, i
    return x


def all_roots(value, prime):
    """Return the sorted distinct roots; a zero root occurs only once."""
    root = square_root(value, prime)
    return sorted({root, (-root) % prime})


def quadratic_residues(prime):
    """Enumerate distinct square residues for a small positive modulus."""
    if prime < 2:
        raise ValueError("Require a modulus of at least two")
    return sorted({value * value % prime for value in range(prime)})
