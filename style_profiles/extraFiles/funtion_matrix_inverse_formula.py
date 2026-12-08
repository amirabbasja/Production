"""Matrix inverse formula.

Standalone mathematical Python file, topic 161 of 200.

Solving A x=b directly is more efficient than explicitly forming an inverse.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# Solving A x=b directly is more efficient than explicitly forming an inverse.


def inverse(matrix):
    """Compute a numerical inverse of a nonsingular square matrix."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Require a square matrix")
    return np.linalg.solve(matrix, np.eye(matrix.shape[0]))


def adjugate_inverse(matrix):
    """Use adj(A)/det(A) with exact symbolic arithmetic."""
    matrix = sp.Matrix(matrix)
    if matrix.rows != matrix.cols:
        raise ValueError("Require a square matrix")
    determinant = matrix.det()
    if determinant == 0:
        raise ValueError("A singular matrix is not invertible")
    return matrix.adjugate() / determinant


def pseudoinverse(matrix, cutoff=1e-15):
    """Return the Moore–Penrose pseudoinverse for rectangular or singular data."""
    if cutoff < 0:
        raise ValueError("cutoff must be nonnegative")
    return np.linalg.pinv(np.asarray(matrix), rcond=cutoff)


def rank_one_update(matrix_inverse, first, second):
    """Apply Sherman–Morrison to invert A+u vᵀ from A inverse."""
    inv = np.asarray(matrix_inverse)
    first, second = np.asarray(first), np.asarray(second)
    if inv.shape != (len(first), len(first)) or second.shape != first.shape:
        raise ValueError("Dimensions do not agree")
    denominator = 1 + second @ inv @ first
    if abs(denominator) < np.finfo(float).eps:
        raise np.linalg.LinAlgError("The updated matrix is singular or nearly singular")
    return inv - np.outer(inv @ first, second @ inv) / denominator


def inverse_derivative(matrix, perturbation):
    """Return -A inverse * perturbation * A inverse."""
    inv = inverse(matrix)
    return -inv @ np.asarray(perturbation) @ inv


def residual(matrix):
    """Measure the infinity norm of A*A inverse-I."""
    matrix = np.asarray(matrix)
    return float(
        np.linalg.norm(matrix @ inverse(matrix) - np.eye(len(matrix)), ord=np.inf)
    )
