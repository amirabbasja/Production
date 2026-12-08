"""Rank–nullity theorem.

Standalone mathematical Python file, topic 163 of 200.

Numerical rank depends on scale and the chosen singular-value tolerance.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# Numerical rank depends on scale and the chosen singular-value tolerance.


def exact_decomposition(matrix):
    """Return exact rank and bases of the kernel, image and row space."""
    matrix = sp.Matrix(matrix)
    rank = matrix.rank()
    return {
        "rank": rank,
        "nullity": matrix.cols - rank,
        "domain_dimension": matrix.cols,
        "nullspace": matrix.nullspace(),
        "columnspace": matrix.columnspace(),
        "rowspace": matrix.rowspace(),
        "rref": matrix.rref(),
    }


def numerical_decomposition(matrix, tolerance=None):
    """Use a single SVD threshold for consistent numerical rank and nullity."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError("Supply a nonempty matrix")
    u, s, vh = np.linalg.svd(matrix, full_matrices=True)
    if tolerance is None:
        tolerance = max(matrix.shape) * np.finfo(float).eps * s[0]
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    rank = int(np.count_nonzero(s > tolerance))
    return {
        "rank": rank,
        "nullity": matrix.shape[1] - rank,
        "threshold": tolerance,
        "kernel_basis": vh[rank:].conj().T,
        "image_basis": u[:, :rank],
        "singular_values": s,
    }


def kernel_projector(matrix, tolerance=None):
    """Construct the orthogonal projector onto the numerical nullspace."""
    basis = numerical_decomposition(matrix, tolerance)["kernel_basis"]
    return basis @ basis.conj().T


def image_projector(matrix, tolerance=None):
    """Construct the orthogonal projector onto the numerical column space."""
    basis = numerical_decomposition(matrix, tolerance)["image_basis"]
    return basis @ basis.conj().T


def compatibility_residual(matrix, right_hand_side, tolerance=None):
    """Measure the portion of b outside the column space of A."""
    matrix = np.asarray(matrix)
    rhs = np.asarray(right_hand_side)
    if rhs.shape != (matrix.shape[0],):
        raise ValueError("The right-hand side must match matrix rows")
    return rhs - image_projector(matrix, tolerance) @ rhs
