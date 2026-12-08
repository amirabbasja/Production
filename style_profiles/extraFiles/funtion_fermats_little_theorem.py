"""Fermat's little theorem.

Standalone mathematical Python file, topic 181 of 200.

Primality is checked before applying prime-field exponent identities.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Primality is checked before applying prime-field exponent identities.


def residue(value, prime):
    """Evaluate a**p-a modulo a validated prime."""
    from sympy import isprime

    if not isinstance(prime, int) or not isprime(prime):
        raise ValueError("Require a prime modulus")
    return (pow(value, prime, prime) - value) % prime


def reduced_power(value, exponent, prime):
    """Reduce a nonnegative exponent modulo p-1 for nonzero residues."""
    from sympy import isprime

    if not isprime(prime) or exponent < 0:
        raise ValueError("Require a prime modulus and nonnegative exponent")
    value %= prime
    if exponent == 0:
        return 1 % prime
    if value == 0:
        return 0
    return pow(value, exponent % (prime - 1), prime)


def inverse(value, prime):
    """Compute a**(p-2) only when a is a unit modulo the prime."""
    from sympy import isprime

    if not isprime(prime) or value % prime == 0:
        raise ValueError("Require a nonzero residue modulo a prime")
    return pow(value, prime - 2, prime)


def modular_binomial(n, k, prime):
    """Compute a binomial coefficient for 0<=k<=n<p with factorial inverses."""
    from sympy import isprime

    if not isprime(prime) or not 0 <= k <= n < prime:
        raise ValueError("Require 0 <= k <= n < prime")
    numerator, denominator = 1, 1
    k = min(k, n - k)
    for index in range(1, k + 1):
        numerator = numerator * (n - index + 1) % prime
        denominator = denominator * index % prime
    return numerator * inverse(denominator, prime) % prime


def power_table(prime):
    """Return a^(p-1) residues for every nonzero field element."""
    from sympy import isprime

    if not isprime(prime):
        raise ValueError("Require a prime modulus")
    return [pow(value, prime - 1, prime) for value in range(1, prime)]
