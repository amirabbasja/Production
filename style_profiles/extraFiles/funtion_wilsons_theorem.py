"""Wilson's theorem.

Standalone mathematical Python file, topic 183 of 200.

Wilson screening is exact but impractical for large candidates.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Wilson screening is exact but impractical for large candidates.


def factorial_residue(number):
    """Evaluate (n-1)! modulo n incrementally."""
    if not isinstance(number, int) or number < 2:
        raise ValueError("Require an integer n >= 2")
    result = 1
    for value in range(2, number):
        result = result * value % number
    return result


def is_prime(number):
    """Use Wilson's exact equivalence; running time is linear in n."""
    if not isinstance(number, int):
        raise ValueError("Candidate must be an integer")
    return number >= 2 and factorial_residue(number) == number - 1


def wilson_quotient(prime):
    """Return ((p-1)!+1)/p as an exact integer for a prime p."""
    if not is_prime(prime):
        raise ValueError("The Wilson quotient requires a prime")
    return (math.factorial(prime - 1) + 1) // prime


def is_wilson_prime(prime):
    """Recognize primes whose Wilson quotient is divisible by the prime."""
    if not is_prime(prime):
        return False
    # Computing the factorial modulo p² avoids materializing the factorial.
    value = 1
    modulus = prime * prime
    for k in range(2, prime):
        value = value * k % modulus
    return (value + 1) % modulus == 0


def inverse_by_pairing(value, prime):
    """Compute an inverse by a finite search in the validated prime field."""
    if not is_prime(prime) or value % prime == 0:
        raise ValueError("Require a nonzero residue and a prime modulus")
    for candidate in range(1, prime):
        if value * candidate % prime == 1:
            return candidate
    raise ArithmeticError("No inverse found")
