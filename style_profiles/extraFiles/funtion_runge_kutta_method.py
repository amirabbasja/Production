"""Runge–Kutta method.

Standalone mathematical Python file, topic 194 of 200.

This explicit method has global order four for smooth problems and can be unsuitable for stiff equations.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# This explicit method has global order four for smooth problems and can be unsuitable
# for stiff equations.


def advance(function, time, state, step):
    """Take one classical fourth-order Runge–Kutta step."""
    state = np.asarray(state, float)
    if step == 0 or not np.isfinite(step):
        raise ValueError("Step must be finite and nonzero")

    def derivative(t, y):
        value = np.asarray(function(t, y), float)
        if value.shape != state.shape or np.any(~np.isfinite(value)):
            raise ArithmeticError("Derivative shape changed or values are nonfinite")
        return value

    first = derivative(time, state)
    second = derivative(time + step / 2, state + step * first / 2)
    third = derivative(time + step / 2, state + step * second / 2)
    fourth = derivative(time + step, state + step * third)
    return state + step * (first + 2 * second + 2 * third + fourth) / 6


def solve(function, initial, start=0, stop=1, steps=100):
    """Integrate on a uniform grid, retaining every scalar or vector state."""
    if steps < 1 or not isinstance(steps, int) or start == stop:
        raise ValueError("Require positive integer steps and distinct time endpoints")
    times = np.linspace(start, stop, steps + 1)
    initial = np.asarray(initial, float)
    if np.any(~np.isfinite(initial)):
        raise ValueError("Initial state must be finite")
    states = np.empty((steps + 1,) + initial.shape)
    states[0] = initial
    for index in range(steps):
        states[index + 1] = advance(
            function, times[index], states[index], times[index + 1] - times[index]
        )
    return times, states


def refinement(function, initial, start=0, stop=1, steps=100):
    """Estimate endpoint discretization error by step doubling."""
    _, coarse = solve(function, initial, start, stop, steps)
    times, fine = solve(function, initial, start, stop, 2 * steps)
    estimate = np.abs(fine[-1] - coarse[-1]) / (15)
    return {"times": times, "states": fine, "endpoint_error_estimate": estimate}


def linear_stability(z):
    """Return the amplification factor for y'=lambda*y, z=lambda*dt."""
    z = np.asarray(z, dtype=complex)
    return 1 + z + z * z / 2 + z**3 / 6 + z**4 / 24


def stable(z):
    """Identify points in the absolute-stability region."""
    return np.abs(linear_stability(z)) <= 1
