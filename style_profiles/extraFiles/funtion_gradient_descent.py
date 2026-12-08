"""Gradient descent.

Standalone mathematical Python file, topic 189 of 200.

For general nonconvex objectives a small gradient indicates stationarity, not a global minimum.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# For general nonconvex objectives a small gradient indicates stationarity, not a global
# minimum.


def minimize(
    objective,
    gradient,
    initial,
    tolerance=1e-8,
    max_iterations=1000,
    initial_step=1,
    contraction=0.5,
    armijo=1e-4,
):
    """Use steepest descent with Armijo backtracking and gradient stopping."""
    if tolerance <= 0 or max_iterations < 1 or initial_step <= 0:
        raise ValueError("Require positive stopping and step parameters")
    if not 0 < contraction < 1 or not 0 < armijo < 1:
        raise ValueError("Backtracking constants must be in (0,1)")
    point = np.asarray(initial, float).copy()
    history = []
    for iteration in range(max_iterations):
        value = float(objective(point))
        direction = np.asarray(gradient(point), float)
        if (
            direction.shape != point.shape
            or not np.isfinite(value)
            or np.any(~np.isfinite(direction))
        ):
            raise ArithmeticError(
                "Objective and gradient must be finite and dimensionally consistent"
            )
        norm = float(np.linalg.norm(direction))
        history.append(
            {
                "iteration": iteration,
                "point": point.copy(),
                "value": value,
                "gradient_norm": norm,
            }
        )
        if norm <= tolerance:
            return {"point": point, "value": value, "history": history}
        step = initial_step
        for _ in range(80):
            candidate = point - step * direction
            candidate_value = float(objective(candidate))
            if (
                np.isfinite(candidate_value)
                and candidate_value <= value - armijo * step * norm**2
            ):
                break
            step *= contraction
        else:
            raise ArithmeticError("Backtracking could not find sufficient decrease")
        history[-1]["step"] = step
        point = candidate
    raise ArithmeticError("Gradient descent exhausted its iteration budget")


def quadratic_objective(matrix, linear):
    """Return callbacks for 0.5*xᵀAx-bᵀx with a symmetric matrix."""
    matrix, linear = np.asarray(matrix, float), np.asarray(linear, float)
    if matrix.shape != (len(linear), len(linear)) or not np.allclose(matrix, matrix.T):
        raise ValueError("Require a symmetric matrix and matching linear vector")
    return lambda x: 0.5 * x @ matrix @ x - linear @ x, lambda x: matrix @ x - linear


def optimal_quadratic_step(matrix, gradient):
    """Find the exact steepest-descent line minimizer for positive curvature."""
    gradient = np.asarray(gradient, float)
    denominator = gradient @ np.asarray(matrix) @ gradient
    if denominator <= 0:
        raise ValueError("Positive directional curvature is required")
    return float((gradient @ gradient) / denominator)
