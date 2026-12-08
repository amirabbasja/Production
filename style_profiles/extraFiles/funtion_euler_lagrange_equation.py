"""Euler–Lagrange equation.

Standalone mathematical Python file, topic 117 of 200.

Coordinates must be distinct symbolic functions of time; singular Lagrangians may not determine accelerations.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Coordinates must be distinct symbolic functions of time; singular Lagrangians may not
# determine accelerations.


def equation(lagrangian, position, time):
    """Construct d/dt(dL/dq')-dL/dq for a symbolic trajectory q(t)."""
    velocity = sp.diff(position, time)
    return sp.simplify(
        sp.diff(sp.diff(lagrangian, velocity), time) - sp.diff(lagrangian, position)
    )


def system(lagrangian, positions, time):
    """Generate coupled equations for several generalized coordinates."""
    if not positions:
        raise ValueError("At least one generalized coordinate is required")
    return [equation(lagrangian, position, time) for position in positions]


def momentum(lagrangian, position, time):
    """Compute the canonical momentum conjugate to one coordinate."""
    return sp.diff(lagrangian, sp.diff(position, time))


def energy(lagrangian, positions, time):
    """Form the energy function sum(q' p)-L."""
    return sp.simplify(
        sum(sp.diff(q, time) * momentum(lagrangian, q, time) for q in positions)
        - lagrangian
    )


def acceleration_system(lagrangian, positions, time):
    """Solve Euler–Lagrange equations for the highest time derivatives."""
    accelerations = [sp.diff(q, time, 2) for q in positions]
    return sp.solve(system(lagrangian, positions, time), accelerations, dict=True)


def forced_system(lagrangian, positions, forces, time):
    """Include supplied generalized forces on the equation right sides."""
    if len(positions) != len(forces):
        raise ValueError("One generalized force is required per coordinate")
    return [
        sp.Eq(value, force)
        for value, force in zip(system(lagrangian, positions, time), forces)
    ]


def cyclic_coordinates(lagrangian, positions):
    """Identify coordinates absent explicitly from the Lagrangian."""
    return [q for q in positions if sp.simplify(sp.diff(lagrangian, q)) == 0]
