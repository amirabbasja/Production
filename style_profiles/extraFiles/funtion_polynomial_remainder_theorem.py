"""Polynomial remainder theorem.

Standalone mathematical Python file, topic 3 of 200.

Coefficient sequences use descending powers throughout.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Coefficient sequences use descending powers throughout.


def synthetic_division(coefficients, root):
    """Divide descending-power coefficients by x-root."""
    values = list(coefficients)
    if len(values) < 2:
        raise ValueError("Supply a polynomial of degree at least one")
    quotient = [values[0]]
    for value in values[1:-1]:
        quotient.append(value + root * quotient[-1])
    remainder = values[-1] + root * quotient[-1]
    return quotient, remainder


def remainder(coefficients, root):
    """Evaluate the remainder with Horner's recurrence."""
    value = 0
    for coefficient in coefficients:
        value = value * root + coefficient
    return value


def repeated_division(coefficients, root, count):
    """Extract coefficients of the Taylor expansion around root."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    current = list(coefficients)
    local_coefficients = []
    for _ in range(min(count, len(current))):
        if len(current) == 1:
            local_coefficients.append(current[0])
            break
        current, value = synthetic_division(current, root)
        local_coefficients.append(value)
    return current, local_coefficients


def reconstruct(quotient, root, remainder_value):
    """Recover the dividend, including its constant remainder."""
    result = np.polymul(quotient, [1, -root])
    result[-1] += remainder_value
    return result


def evaluate_many(coefficients, points):
    """Evaluate at several division roots in a vectorized recurrence."""
    points = np.asarray(points)
    result = np.zeros_like(
        points, dtype=np.result_type(points, np.asarray(coefficients))
    )
    for coefficient in coefficients:
        result = result * points + coefficient
    return result
