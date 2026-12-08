"""Multinomial theorem.

Standalone mathematical Python file, topic 18 of 200.

Explicit expansion has combinatorial cost in degree and number of variables.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Explicit expansion has combinatorial cost in degree and number of variables.


def compositions(total, parts):
    """Yield ordered nonnegative exponent tuples with a fixed sum."""
    if total < 0 or parts < 1:
        raise ValueError("Require total >= 0 and parts >= 1")
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in compositions(total - first, parts - 1):
            yield (first,) + tail


def coefficient(exponents):
    """Compute a multinomial coefficient using exact integer division."""
    exponents = tuple(exponents)
    if any(not isinstance(k, int) or k < 0 for k in exponents):
        raise ValueError("Exponents must be nonnegative integers")
    result = math.factorial(sum(exponents))
    for exponent in exponents:
        result //= math.factorial(exponent)
    return result


def expansion(values, degree):
    """Return the exponent tuple, coefficient and value of every term."""
    values = tuple(values)
    result = []
    for powers in compositions(degree, len(values)):
        factor = coefficient(powers)
        value = factor
        for base, power in zip(values, powers):
            value *= base**power
        result.append((powers, factor, value))
    return result


def evaluate(values, degree):
    """Sum the explicitly expanded terms."""
    return sum(term[2] for term in expansion(values, degree))


def number_of_terms(variables, degree):
    """Count monomials using the stars-and-bars formula."""
    if variables < 1 or degree < 0:
        raise ValueError("Require a positive variable count and nonnegative degree")
    return math.comb(variables + degree - 1, degree)
