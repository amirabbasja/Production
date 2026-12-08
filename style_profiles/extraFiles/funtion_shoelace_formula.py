"""Shoelace formula.

Standalone mathematical Python file, topic 28 of 200.

Self-intersections produce algebraic area, which can differ from filled area.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Self-intersections produce algebraic area, which can differ from filled area.


def signed_area(vertices):
    """Compute oriented polygon area; the closing vertex is optional."""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
        raise ValueError("Supply at least three two-dimensional vertices")
    x, y = vertices.T
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def area(vertices):
    """Discard winding orientation from the signed area."""
    return abs(signed_area(vertices))


def centroid(vertices):
    """Compute the area-weighted centroid of a simple polygon."""
    points = np.asarray(vertices, dtype=float)
    signed = signed_area(points)
    if signed == 0:
        raise ValueError("A zero-area polygon has no area centroid")
    following = np.roll(points, -1, axis=0)
    cross = points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]
    return np.sum((points + following) * cross[:, None], axis=0) / (6 * signed)


def perimeter(vertices):
    """Sum cyclic edge lengths."""
    points = np.asarray(vertices, dtype=float)
    signed_area(points)  # Reuse shape validation.
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())


def winding(vertices):
    """Identify clockwise, counterclockwise or degenerate ordering."""
    signed = signed_area(vertices)
    return (
        "counterclockwise"
        if signed > 0
        else "clockwise"
        if signed < 0
        else "degenerate"
    )


def translate(vertices, offset):
    """Translate a polygon while retaining its vertex order."""
    points = np.asarray(vertices, dtype=float)
    signed_area(points)
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (2,):
        raise ValueError("A planar translation requires two components")
    return points + offset
