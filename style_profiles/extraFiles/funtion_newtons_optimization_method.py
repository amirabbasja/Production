"""Newton's optimization method.

Standalone mathematical Python file, topic 190 of 200.

The safeguarded method can converge to stationary points; positive-definite local curvature is needed for a minimum.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The safeguarded method can converge to stationary points; positive-definite local
# curvature is needed for a minimum.


def minimize(objective, gradient, hessian, initial, tolerance=1e-8, max_iterations=100):
    """Use damped Newton steps with a descent-direction safeguard."""
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Require a positive tolerance and iteration budget")
    point = np.asarray(initial, float).copy()
    if point.ndim != 1:
        raise ValueError("Initial point must be a vector")
    history = []
    for iteration in range(max_iterations):
        value = float(objective(point))
        g, h = np.asarray(gradient(point), float), np.asarray(hessian(point), float)
        if g.shape != point.shape or h.shape != (len(point), len(point)):
            raise ValueError("Gradient or Hessian dimensions do not match")
        if not np.isfinite(value) or np.any(~np.isfinite(g)) or np.any(~np.isfinite(h)):
            raise ArithmeticError("Nonfinite objective, gradient or Hessian")
        history.append(
            {
                "iteration": iteration,
                "point": point.copy(),
                "value": value,
                "gradient_norm": float(np.linalg.norm(g)),
            }
        )
        if np.linalg.norm(g) <= tolerance:
            return {"point": point, "value": value, "history": history}
        try:
            direction = -np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            direction = -g
        if g @ direction >= 0:
            direction = -g
        step = 1.0
        for _ in range(80):
            candidate = point + step * direction
            candidate_value = float(objective(candidate))
            if np.isfinite(
                candidate_value
            ) and candidate_value <= value + 1e-4 * step * (g @ direction):
                break
            step *= 0.5
        else:
            raise ArithmeticError("Line search failed")
        history[-1]["step"] = step
        point = candidate
    raise ArithmeticError("Newton minimization exhausted its budget")


def newton_decrement(gradient, hessian):
    """Return sqrt(gᵀH^-1g) when the Hessian is positive definite."""
    gradient, hessian = np.asarray(gradient, float), np.asarray(hessian, float)
    np.linalg.cholesky(hessian)
    squared = gradient @ np.linalg.solve(hessian, gradient)
    return float(np.sqrt(max(0, squared)))


def regularized_direction(gradient, hessian, shift=1e-6):
    """Compute a shifted-Hessian direction without an explicit inverse."""
    hessian = np.asarray(hessian, float)
    if shift <= 0:
        raise ValueError("shift must be positive")
    return -np.linalg.solve(hessian + shift * np.eye(len(hessian)), gradient)
