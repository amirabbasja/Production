"""Wave equation.

Standalone mathematical Python file, topic 121 of 200.

The finite-domain solver enforces zero endpoint displacement at every time step.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The finite-domain solver enforces zero endpoint displacement at every time step.


def solve(displacement, velocity, length, speed, duration, steps):
    """Solve u_tt=c²u_xx with a centered, fixed-endpoint scheme."""
    displacement, velocity = (
        np.asarray(displacement, float),
        np.asarray(velocity, float),
    )
    if (
        displacement.ndim != 1
        or displacement.shape != velocity.shape
        or len(displacement) < 3
    ):
        raise ValueError("Initial arrays must have matching one-dimensional shapes")
    if min(length, speed, duration) <= 0 or steps < 1:
        raise ValueError("Require positive physical parameters and time steps")
    dx, dt = length / (len(displacement) - 1), duration / steps
    courant = speed * dt / dx
    if courant > 1:
        raise ValueError("Centered wave scheme requires c*dt/dx <= 1")
    history = np.zeros((steps + 1, len(displacement)))
    history[0, 1:-1] = displacement[1:-1]
    laplacian = history[0, 2:] - 2 * history[0, 1:-1] + history[0, :-2]
    history[1, 1:-1] = (
        history[0, 1:-1] + dt * velocity[1:-1] + 0.5 * courant**2 * laplacian
    )
    for n in range(1, steps):
        laplacian = history[n, 2:] - 2 * history[n, 1:-1] + history[n, :-2]
        history[n + 1, 1:-1] = (
            2 * history[n, 1:-1] - history[n - 1, 1:-1] + courant**2 * laplacian
        )
    return (
        np.linspace(0, length, len(displacement)),
        np.linspace(0, duration, steps + 1),
        history,
    )


def dalembert(x, time, displacement, velocity, speed=1):
    """Evaluate the infinite-line d'Alembert solution by adaptive integration."""
    from scipy.integrate import quad

    if speed <= 0:
        raise ValueError("Wave speed must be positive")
    lower, upper = x - speed * time, x + speed * time
    integral, error = quad(velocity, lower, upper)
    return 0.5 * (displacement(lower) + displacement(upper)) + integral / (
        2 * speed
    ), error / (2 * speed)


def standing_mode(x, time, length=1, speed=1, mode=1):
    """Return a unit-amplitude standing wave with zero initial velocity."""
    if length <= 0 or speed <= 0 or mode < 1:
        raise ValueError("Require positive physical parameters")
    k = mode * np.pi / length
    return np.sin(k * np.asarray(x)) * np.cos(speed * k * np.asarray(time))


def energy(displacement, velocity, dx, speed=1):
    """Approximate kinetic plus strain energy at one time slice."""
    if dx <= 0 or speed <= 0:
        raise ValueError("Spacing and wave speed must be positive")
    gradient = np.diff(np.asarray(displacement)) / dx
    return float(
        0.5 * dx * (np.sum(np.asarray(velocity) ** 2) + speed**2 * np.sum(gradient**2))
    )
