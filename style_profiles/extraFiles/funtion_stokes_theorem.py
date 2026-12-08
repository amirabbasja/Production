"""Stokes' theorem.

Standalone mathematical Python file, topic 105 of 200.

The surface normal and boundary traversal must obey the right-hand rule.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The surface normal and boundary traversal must obey the right-hand rule.


def curl(field, coordinates):
    """Return the three-dimensional curl in a right-handed coordinate system."""
    if len(field) != 3 or len(coordinates) != 3:
        raise ValueError("A spatial field requires three components and coordinates")
    p, q, r = field
    x, y, z = coordinates
    return sp.Matrix(
        [
            sp.diff(r, y) - sp.diff(q, z),
            sp.diff(p, z) - sp.diff(r, x),
            sp.diff(q, x) - sp.diff(p, y),
        ]
    )


def surface_density(field, coordinates, surface, u, v):
    """Pull curl(F) dot (r_u cross r_v) back to the parameter plane."""
    surface = sp.Matrix(surface)
    normal = surface.diff(u).cross(surface.diff(v))
    substitutions = dict(zip(coordinates, surface))
    pulled = curl(field, coordinates).subs(substitutions, simultaneous=True)
    return sp.simplify(pulled.dot(normal))


def surface_integral(field, coordinates, surface, u, v, u_bounds, v_bounds):
    """Integrate on a rectangular parameter domain with induced orientation."""
    density = surface_density(field, coordinates, surface, u, v)
    return sp.integrate(density, (u, *u_bounds), (v, *v_bounds))


def boundary_integral(field, coordinates, curve, parameter, bounds):
    """Compute the circulation of a parameterized boundary curve."""
    curve = sp.Matrix(curve)
    pulled = sp.Matrix(field).subs(dict(zip(coordinates, curve)), simultaneous=True)
    return sp.integrate(pulled.dot(curve.diff(parameter)), (parameter, *bounds))


def unit_normal(surface, u, v):
    """Return the oriented unit normal where the parameterization is regular."""
    surface = sp.Matrix(surface)
    normal = surface.diff(u).cross(surface.diff(v))
    length = sp.sqrt(normal.dot(normal))
    return sp.simplify(normal / length)


def flux_callable(field, coordinates, surface, u, v):
    """Compile the surface curl density for numerical quadrature."""
    return sp.lambdify(
        (u, v), surface_density(field, coordinates, surface, u, v), "numpy"
    )
