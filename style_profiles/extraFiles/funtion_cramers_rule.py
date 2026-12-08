"""Cramer's rule.

Standalone mathematical Python file, topic 159 of 200.

Determinant ratios are educational and expensive for large systems; exact_solve avoids floating-point determinants.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# Determinant ratios are educational and expensive for large systems; exact_solve avoids
# floating-point determinants.


def solve(matrix, right_hand_side):
    """Solve a small square system through determinant ratios."""
    matrix, right_hand_side = (
        np.asarray(matrix, float),
        np.asarray(right_hand_side, float),
    )
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or right_hand_side.shape != (matrix.shape[0],)
    ):
        raise ValueError("Require a square matrix and a matching vector")
    determinant = np.linalg.det(matrix)
    if determinant == 0:
        raise np.linalg.LinAlgError("Singular coefficient matrix")
    result = np.empty(len(right_hand_side))
    for column in range(len(result)):
        replaced = matrix.copy()
        replaced[:, column] = right_hand_side
        result[column] = np.linalg.det(replaced) / determinant
    return result


def exact_solve(matrix, right_hand_side):
    """Compute exact ratios for symbolic or integer input matrices."""
    matrix = sp.Matrix(matrix)
    rhs = sp.Matrix(right_hand_side)
    if matrix.rows != matrix.cols or rhs.shape != (matrix.rows, 1):
        raise ValueError("Require a square matrix and one right-hand side")
    determinant = matrix.det()
    if determinant == 0:
        raise ValueError("A unique solution requires a nonzero determinant")
    result = []
    for column in range(matrix.cols):
        replaced = matrix.copy()
        replaced[:, column] = rhs
        result.append(sp.simplify(replaced.det() / determinant))
    return sp.Matrix(result)


def determinant_ratios(matrix, right_hand_side):
    """Expose numerator and denominator determinants for explanation."""
    matrix, rhs = sp.Matrix(matrix), sp.Matrix(right_hand_side)
    denominator = matrix.det()
    numerators = []
    for column in range(matrix.cols):
        replaced = matrix.copy()
        replaced[:, column] = rhs
        numerators.append(replaced.det())
    return {"numerators": numerators, "denominator": denominator}


def residual(matrix, right_hand_side):
    """Return the numerical residual of the determinant-ratio solution."""
    return np.asarray(matrix) @ solve(matrix, right_hand_side) - np.asarray(
        right_hand_side
    )
