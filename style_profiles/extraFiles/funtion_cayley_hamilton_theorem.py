"""Cayley–Hamilton theorem.

Standalone mathematical Python file, topic 162 of 200.

Exact symbolic arithmetic avoids mistaking floating-point residuals for failures of the theorem.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Exact symbolic arithmetic avoids mistaking floating-point residuals for failures of
# the theorem.


def characteristic_polynomial(matrix, variable=None):
    """Return det(lambda I-A) with exact symbolic coefficients."""
    matrix = sp.Matrix(matrix)
    if matrix.rows != matrix.cols:
        raise ValueError("Require a square matrix")
    variable = sp.Symbol("lambda") if variable is None else variable
    return matrix.charpoly(variable).as_poly()


def evaluate_polynomial(matrix, coefficients):
    """Use matrix Horner evaluation on descending scalar coefficients."""
    matrix = sp.Matrix(matrix)
    if matrix.rows != matrix.cols:
        raise ValueError("Require a square matrix")
    result = sp.zeros(matrix.rows)
    identity = sp.eye(matrix.rows)
    for coefficient in coefficients:
        result = result * matrix + coefficient * identity
    return result.applyfunc(sp.simplify)


def characteristic_residual(matrix):
    """Evaluate p_A(A), which is exactly zero by Cayley–Hamilton."""
    return evaluate_polynomial(matrix, characteristic_polynomial(matrix).all_coeffs())


def reduce_power(matrix, exponent):
    """Reduce a nonnegative matrix power modulo its characteristic polynomial."""
    if exponent < 0:
        raise ValueError("exponent must be nonnegative")
    polynomial = characteristic_polynomial(matrix)
    variable = polynomial.gen
    reduced = sp.rem(variable**exponent, polynomial.as_expr(), variable)
    coefficients = sp.Poly(reduced, variable).all_coeffs()
    return evaluate_polynomial(matrix, coefficients)


def inverse_from_characteristic(matrix):
    """Recover A inverse as a polynomial in A if the constant term is nonzero."""
    coefficients = characteristic_polynomial(matrix).all_coeffs()
    if coefficients[-1] == 0:
        raise ValueError("The matrix is singular")
    return -evaluate_polynomial(matrix, coefficients[:-1]) / coefficients[-1]


def trace_and_determinant(matrix):
    """Extract two invariants directly from characteristic coefficients."""
    matrix = sp.Matrix(matrix)
    coefficients = characteristic_polynomial(matrix).all_coeffs()
    return {
        "trace": -coefficients[1],
        "determinant": (-1) ** matrix.rows * coefficients[-1],
    }
