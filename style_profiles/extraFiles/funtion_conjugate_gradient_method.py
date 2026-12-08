"""Conjugate gradient method.

Standalone mathematical Python file, topic 191 of 200.

Dense Cholesky validation makes this educational version unsuitable for very large sparse systems.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Dense Cholesky validation makes this educational version unsuitable for very large
# sparse systems.


def solve(
    matrix, rhs, initial=None, tolerance=1e-10, max_iterations=None, preconditioner=None
):
    """Solve an SPD real system with optional inverse-preconditioner callback."""
    matrix, rhs = np.asarray(matrix, float), np.asarray(rhs, float)
    if (
        rhs.ndim != 1
        or matrix.shape != (len(rhs), len(rhs))
        or not np.allclose(matrix, matrix.T)
    ):
        raise ValueError("Require a symmetric matrix and matching vector")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    np.linalg.cholesky(matrix)  # Establish positive definiteness before iteration.
    point = np.zeros_like(rhs) if initial is None else np.asarray(initial, float).copy()
    if point.shape != rhs.shape:
        raise ValueError("Initial vector must match the right-hand side")
    maximum = 10 * len(rhs) if max_iterations is None else max_iterations
    if maximum < 1:
        raise ValueError("Iteration budget must be positive")
    apply = (lambda r: r.copy()) if preconditioner is None else preconditioner
    residual = rhs - matrix @ point
    z = np.asarray(apply(residual))
    direction = z.copy()
    rz = residual @ z
    history = []
    scale = max(1, np.linalg.norm(rhs))
    for iteration in range(maximum):
        norm = float(np.linalg.norm(residual))
        history.append({"iteration": iteration, "residual_norm": norm})
        if norm <= tolerance * scale:
            return {"solution": point, "history": history}
        product = matrix @ direction
        curvature = direction @ product
        if curvature <= 0 or rz <= 0:
            raise ArithmeticError(
                "Positive curvature and an SPD preconditioner are required"
            )
        alpha = rz / curvature
        point += alpha * direction
        residual -= alpha * product
        next_z = np.asarray(apply(residual))
        next_rz = residual @ next_z
        direction = next_z + (next_rz / rz) * direction
        z, rz = next_z, next_rz
    if np.linalg.norm(rhs - matrix @ point) <= tolerance * scale:
        return {"solution": point, "history": history}
    raise ArithmeticError("Conjugate gradient exhausted its iteration budget")


def jacobi_preconditioner(matrix):
    """Return a diagonal inverse-preconditioner action."""
    diagonal = np.diag(np.asarray(matrix, float))
    if np.any(diagonal <= 0):
        raise ValueError("The diagonal must be positive")
    return lambda residual: np.asarray(residual) / diagonal
