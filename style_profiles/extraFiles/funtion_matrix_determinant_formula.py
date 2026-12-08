"""Matrix determinant formula.

Standalone mathematical Python file, topic 160 of 200.

Recursive Laplace expansion has factorial complexity and is intended for small examples.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# Recursive Laplace expansion has factorial complexity and is intended for small
# examples.


def determinant(matrix):
    """Evaluate a numerical determinant through the linear algebra backend."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A determinant requires a square matrix")
    return np.linalg.det(matrix)


def signed_log_determinant(matrix):
    """Avoid overflow and underflow by keeping sign and log magnitude separate."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Require a square matrix")
    return np.linalg.slogdet(matrix)


def laplace_expansion(matrix):
    """Compute an exact recursive cofactor expansion on small matrices."""
    matrix = sp.Matrix(matrix)
    if matrix.rows != matrix.cols:
        raise ValueError("Require a square matrix")
    if matrix.rows == 0:
        return sp.Integer(1)
    if matrix.rows == 1:
        return matrix[0, 0]
    return sp.expand(
        sum(
            (-1) ** column
            * matrix[0, column]
            * laplace_expansion(matrix.minor_submatrix(0, column))
            for column in range(matrix.cols)
        )
    )


def cofactors(matrix):
    """Return the symbolic matrix of signed minors."""
    matrix = sp.Matrix(matrix)
    if matrix.rows != matrix.cols:
        raise ValueError("Require a square matrix")
    return matrix.cofactor_matrix()


def derivative(matrix):
    """Return the determinant gradient with respect to matrix entries."""
    return cofactors(matrix)


def directional_derivative(matrix, direction):
    """Use the cofactor contraction, which also works at singular matrices."""
    matrix, direction = sp.Matrix(matrix), sp.Matrix(direction)
    if matrix.shape != direction.shape:
        raise ValueError("Direction must match the matrix")
    return sp.simplify(sum(a * b for a, b in zip(cofactors(matrix), direction)))
