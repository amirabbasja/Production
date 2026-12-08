"""Green's theorem.

Standalone mathematical Python file, topic 104 of 200.

Requires a positively oriented simple boundary and a continuously differentiable planar field.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Requires a positively oriented simple boundary and a continuously differentiable
# planar field.


def circulation_integrand(p, q, x, y):
    """Compute the scalar curl for the positively oriented boundary theorem."""
    return sp.diff(q, x) - sp.diff(p, y)


def flux_integrand(p, q, x, y):
    """Compute the planar divergence for outward flux."""
    return sp.diff(p, x) + sp.diff(q, y)


def rectangle_integral(p, q, x, y, x_bounds, y_bounds, form="circulation"):
    """Integrate the relevant area density over an axis-aligned rectangle."""
    if form not in ("circulation", "flux"):
        raise ValueError("form must be circulation or flux")
    density = (
        circulation_integrand(p, q, x, y)
        if form == "circulation"
        else flux_integrand(p, q, x, y)
    )
    return sp.integrate(density, (x, *x_bounds), (y, *y_bounds))


def curve_integral(p, q, x, y, curve_x, curve_y, parameter, bounds):
    """Integrate P dx+Q dy along one parameterized oriented segment."""
    substitutions = {x: curve_x, y: curve_y}
    integrand = p.subs(substitutions, simultaneous=True) * sp.diff(curve_x, parameter)
    integrand += q.subs(substitutions, simultaneous=True) * sp.diff(curve_y, parameter)
    return sp.integrate(integrand, (parameter, *bounds))


def rectangle_boundary(p, q, x, y, x_bounds, y_bounds):
    """Traverse bottom, right, top and left in counterclockwise order."""
    a, b = x_bounds
    c, d = y_bounds
    t = sp.Dummy("t", real=True)
    edges = [
        (t, sp.sympify(c), (a, b)),
        (sp.sympify(b), t, (c, d)),
        (t, sp.sympify(d), (b, a)),
        (sp.sympify(a), t, (d, c)),
    ]
    values = [curve_integral(p, q, x, y, cx, cy, t, bounds) for cx, cy, bounds in edges]
    return {"edges": values, "total": sp.simplify(sum(values))}


def density_callable(p, q, x, y):
    """Compile the scalar curl for numerical area integration."""
    return sp.lambdify((x, y), circulation_integrand(p, q, x, y), "numpy")
