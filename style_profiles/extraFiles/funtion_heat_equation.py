"""Heat equation.

Standalone mathematical Python file, topic 120 of 200.

The solver is one-dimensional with constant diffusivity and fixed Dirichlet boundaries.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The solver is one-dimensional with constant diffusivity and fixed Dirichlet
# boundaries.


def solve(initial, length, diffusivity, duration, steps, left=0, right=0):
    """Solve u_t=alpha*u_xx with explicit Euler and fixed endpoints."""
    initial = np.asarray(initial, float)
    if initial.ndim != 1 or initial.size < 3:
        raise ValueError("Supply at least three initial grid values")
    if length <= 0 or diffusivity <= 0 or duration <= 0 or steps < 1:
        raise ValueError("Physical parameters and step count must be positive")
    dx = length / (len(initial) - 1)
    dt = duration / steps
    ratio = diffusivity * dt / dx**2
    if ratio > 0.5:
        raise ValueError("Explicit heat scheme requires alpha*dt/dx² <= 1/2")
    history = np.empty((steps + 1, len(initial)))
    history[0] = initial
    history[:, 0], history[:, -1] = left, right
    for n in range(steps):
        current = history[n]
        history[n + 1, 1:-1] = current[1:-1] + ratio * (
            current[2:] - 2 * current[1:-1] + current[:-2]
        )
    return (
        np.linspace(0, length, len(initial)),
        np.linspace(0, duration, steps + 1),
        history,
    )


def sine_mode(x, time, length=1, diffusivity=1, mode=1):
    """Return an exact homogeneous-Dirichlet eigenmode solution."""
    if length <= 0 or diffusivity <= 0 or mode < 1:
        raise ValueError("Require positive parameters")
    k = mode * np.pi / length
    return np.sin(k * np.asarray(x)) * np.exp(-diffusivity * k * k * np.asarray(time))


def fundamental_solution(x, time, diffusivity=1):
    """Return the infinite-line heat kernel for strictly positive time."""
    time = np.asarray(time)
    if np.any(time <= 0) or diffusivity <= 0:
        raise ValueError("time and diffusivity must be positive")
    return np.exp(-(np.asarray(x) ** 2) / (4 * diffusivity * time)) / np.sqrt(
        4 * np.pi * diffusivity * time
    )


def stable_step_count(points, length, diffusivity, duration):
    """Choose enough time steps to meet the explicit stability condition."""
    if points < 3 or min(length, diffusivity, duration) <= 0:
        raise ValueError("Invalid grid or physical parameters")
    dx = length / (points - 1)
    return max(1, math.ceil(2 * diffusivity * duration / dx**2))
