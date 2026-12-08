"""Gauss–Seidel method.

Standalone mathematical Python file, topic 192 of 200.

Relaxation changes convergence conditions; spectral_radius describes only the unrelaxed iteration.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Relaxation changes convergence conditions; spectral_radius describes only the
# unrelaxed iteration.


def solve(
    matrix, rhs, initial=None, tolerance=1e-10, max_iterations=1000, relaxation=1
):
    """Iterate using immediately updated components and residual stopping."""
    matrix, rhs = np.asarray(matrix, float), np.asarray(rhs, float)
    if rhs.ndim != 1 or matrix.shape != (len(rhs), len(rhs)):
        raise ValueError("Require a square matrix and matching vector")
    diagonal = np.diag(matrix)
    if np.any(diagonal == 0) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Require nonzero diagonal and positive stopping parameters")
    if not 0 < relaxation < 2:
        raise ValueError("relaxation must lie in (0,2)")
    point = np.zeros_like(rhs) if initial is None else np.asarray(initial, float).copy()
    if point.shape != rhs.shape:
        raise ValueError("Initial vector must match rhs")
    history = []
    scale = max(1, np.linalg.norm(rhs, ord=np.inf))
    for iteration in range(max_iterations):
        residual = float(np.linalg.norm(rhs - matrix @ point, ord=np.inf))
        history.append({"iteration": iteration, "residual_norm": residual})
        if residual <= tolerance * scale:
            return {"solution": point, "history": history}
        previous = point.copy()

        for row in range(len(rhs)):
            before = matrix[row, :row] @ point[:row]
            after = matrix[row, row + 1 :] @ previous[row + 1 :]
            raw = (rhs[row] - before - after) / matrix[row, row]
            point[row] = (1 - relaxation) * previous[row] + relaxation * raw
        if np.any(~np.isfinite(point)):
            raise ArithmeticError("Iteration diverged to nonfinite values")
    if np.linalg.norm(rhs - matrix @ point, ord=np.inf) <= tolerance * scale:
        return {"solution": point, "history": history}
    raise ArithmeticError(
        "Iteration exhausted its budget; convergence is not guaranteed"
    )


def iteration_matrix(matrix):
    """Return the unrelaxed linear error-propagation matrix."""
    matrix = np.asarray(matrix, float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or np.any(np.diag(matrix) == 0)
    ):
        raise ValueError("Require a square matrix with nonzero diagonal")
    return -np.linalg.solve(np.tril(matrix), np.triu(matrix, 1))


def spectral_radius(matrix):
    """A radius below one guarantees convergence for every initial vector."""
    return float(np.max(np.abs(np.linalg.eigvals(iteration_matrix(matrix)))))


def diagonally_dominant(matrix):
    """Check strict row diagonal dominance, a sufficient convergence criterion."""
    matrix = np.asarray(matrix)
    diagonal = np.abs(np.diag(matrix))
    return bool(np.all(diagonal > np.sum(np.abs(matrix), axis=1) - diagonal))
