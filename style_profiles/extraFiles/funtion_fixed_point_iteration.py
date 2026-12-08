"""Fixed-point iteration.

Standalone mathematical Python file, topic 188 of 200.

Convergence is guaranteed only under suitable conditions such as an invariant contraction domain.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Convergence is guaranteed only under suitable conditions such as an invariant
# contraction domain.


def iterate(mapping, initial, tolerance=1e-10, max_iterations=1000, relaxation=1):
    """Iterate x <- (1-omega)x+omega*g(x) on scalar or array states."""
    if tolerance <= 0 or max_iterations < 1 or not 0 < relaxation <= 1:
        raise ValueError("Invalid tolerance, budget or relaxation")
    current = np.asarray(initial, float)
    history = []
    for iteration in range(max_iterations):
        mapped = np.asarray(mapping(current), float)
        if mapped.shape != current.shape or np.any(~np.isfinite(mapped)):
            raise ArithmeticError("Mapping changed shape or returned nonfinite values")
        residual = float(np.linalg.norm((mapped - current).ravel(), ord=np.inf))
        history.append(
            {"iteration": iteration, "point": current.copy(), "residual": residual}
        )
        if residual <= tolerance:
            return {"point": current, "history": history}
        current = (1 - relaxation) * current + relaxation * mapped
    if np.max(np.abs(np.asarray(mapping(current)) - current)) <= tolerance:
        return {"point": current, "history": history}
    raise ArithmeticError("Fixed-point iteration exhausted its budget")


def aitken(sequence):
    """Apply scalar delta-squared acceleration to consecutive triples."""
    sequence = np.asarray(sequence, float)
    if sequence.ndim != 1 or len(sequence) < 3:
        raise ValueError("Supply at least three scalar iterates")
    first = np.diff(sequence)
    second = np.diff(sequence, n=2)
    correction = np.divide(
        first[:-1] ** 2, second, out=np.full_like(second, np.nan), where=second != 0
    )
    return sequence[:-2] - correction


def posterior_error(step_difference, contraction):
    """Bound error from a valid contraction factor and consecutive-step distance."""
    if step_difference < 0 or not 0 <= contraction < 1:
        raise ValueError("Require a nonnegative distance and contraction in [0,1)")
    return contraction * step_difference / (1 - contraction)


def scalar_contraction_estimate(derivative, lower, upper, samples=1000):
    """Sample |g'|; this diagnostic is not a rigorous supremum bound."""
    if lower >= upper or samples < 2:
        raise ValueError("Invalid interval or sample count")
    return max(abs(float(derivative(x))) for x in np.linspace(lower, upper, samples))
