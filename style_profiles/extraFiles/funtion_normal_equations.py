"""Normal equations.

Standalone mathematical Python file, topic 158 of 200.

Normal equations square the spectral condition number; direct QR or SVD fitting is usually more stable.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Normal equations square the spectral condition number; direct QR or SVD fitting is
# usually more stable.


def build(design, targets, weights=None, regularization=0):
    """Construct XᵀWX+lambda*I and XᵀWy without solving them."""
    design, targets = np.asarray(design, float), np.asarray(targets, float)
    if design.ndim != 2 or targets.ndim != 1 or len(targets) != len(design):
        raise ValueError("Design rows must match the target vector")
    weights = np.ones(len(targets)) if weights is None else np.asarray(weights, float)
    if weights.shape != targets.shape or np.any(weights < 0) or regularization < 0:
        raise ValueError("Weights and regularization must be nonnegative")
    gram = design.T @ (weights[:, None] * design)
    gram += regularization * np.eye(design.shape[1])
    rhs = design.T @ (weights * targets)
    return gram, rhs


def solve(design, targets, weights=None, regularization=0):
    """Solve the normal equations; singular systems raise a linear algebra error."""
    gram, rhs = build(design, targets, weights, regularization)
    return np.linalg.solve(gram, rhs)


def gradient(design, targets, coefficients, weights=None, regularization=0):
    """Compute the objective gradient, including the factor two."""
    gram, rhs = build(design, targets, weights, regularization)
    return 2 * (gram @ np.asarray(coefficients) - rhs)


def hessian(design, targets, weights=None, regularization=0):
    """Return the constant Hessian of the weighted quadratic objective."""
    return 2 * build(design, targets, weights, regularization)[0]


def objective(design, targets, coefficients, weights=None, regularization=0):
    """Evaluate weighted squared residuals plus an L2 penalty."""
    build(design, targets, weights, regularization)
    residual = np.asarray(design) @ coefficients - np.asarray(targets)
    weights = np.ones(len(residual)) if weights is None else np.asarray(weights)
    return float(
        np.dot(weights, residual**2)
        + regularization * np.dot(coefficients, coefficients)
    )


def conditioning(design):
    """Compare design and Gram condition numbers to expose numerical amplification."""
    design = np.asarray(design, float)
    return {
        "design": float(np.linalg.cond(design)),
        "gram": float(np.linalg.cond(design.T @ design)),
    }
