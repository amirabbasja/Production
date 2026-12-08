"""Divergence theorem.

Standalone mathematical Python file, topic 106 of 200.

The closed boundary uses outward normals, and the field must be sufficiently regular.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The closed boundary uses outward normals, and the field must be sufficiently regular.


def divergence(field, coordinates):
    """Sum matching coordinate derivatives of the field components."""
    if len(field) != len(coordinates) or not field:
        raise ValueError("Use equally sized nonempty component sequences")
    return sp.simplify(
        sum(sp.diff(value, coordinate) for value, coordinate in zip(field, coordinates))
    )


def box_volume_integral(field, coordinates, bounds):
    """Integrate divergence over an axis-aligned box."""
    if len(bounds) != len(coordinates):
        raise ValueError("One integration interval is required per coordinate")
    result = divergence(field, coordinates)
    for coordinate, interval in zip(coordinates, bounds):
        result = sp.integrate(result, (coordinate, *interval))
    return sp.simplify(result)


def box_face_fluxes(field, coordinates, bounds):
    """Compute outward flux independently on every lower and upper face."""
    if len(field) != len(coordinates) or len(bounds) != len(coordinates):
        raise ValueError("Field, coordinates and intervals must match")
    fluxes = []
    for axis, (component, coordinate, interval) in enumerate(
        zip(field, coordinates, bounds)
    ):
        for endpoint, orientation in ((interval[0], -1), (interval[1], 1)):
            value = orientation * sp.sympify(component).subs(coordinate, endpoint)
            for other, (symbol, limits) in enumerate(zip(coordinates, bounds)):
                if other != axis:
                    value = sp.integrate(value, (symbol, *limits))
            fluxes.append(sp.simplify(value))
    return fluxes


def box_flux(field, coordinates, bounds):
    """Sum outward face contributions without invoking the volume formula."""
    return sp.simplify(sum(box_face_fluxes(field, coordinates, bounds)))


def surface_flux_density(field, coordinates, surface, u, v):
    """Return F(r) dot (r_u cross r_v) on a parameterized surface patch."""
    surface = sp.Matrix(surface)
    normal = surface.diff(u).cross(surface.diff(v))
    pulled = sp.Matrix(field).subs(dict(zip(coordinates, surface)), simultaneous=True)
    return sp.simplify(pulled.dot(normal))
