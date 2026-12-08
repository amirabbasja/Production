"""Poisson equation.

Standalone mathematical Python file, topic 119 of 200.

The source convention is Δu=f. Boundary callbacks take scalar x,y coordinates.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp
from scipy import sparse
from scipy.sparse.linalg import spsolve

# The source convention is Δu=f. Boundary callbacks take scalar x,y coordinates.


def solve_rectangle(x, y, boundary, source):
    """Solve Δu=f with Dirichlet data on a uniform rectangular grid.

    The array is indexed [y_index,x_index]. A five-point stencil gives
    second-order spatial accuracy for sufficiently smooth solutions.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 3 or len(y) < 3:
        raise ValueError("Require one-dimensional grids with at least three points")
    dx, dy = x[1] - x[0], y[1] - y[0]
    if (
        dx <= 0
        or dy <= 0
        or not np.allclose(np.diff(x), dx)
        or not np.allclose(np.diff(y), dy)
    ):
        raise ValueError("Grids must be uniform and increasing")
    nx, ny = len(x) - 2, len(y) - 2
    matrix = sparse.lil_matrix((nx * ny, nx * ny))
    rhs = np.zeros(nx * ny)
    solution = np.zeros((len(y), len(x)))
    for j in range(len(y)):
        for i in range(len(x)):
            if j in (0, len(y) - 1) or i in (0, len(x) - 1):
                solution[j, i] = boundary(x[i], y[j])
    for j in range(1, len(y) - 1):
        for i in range(1, len(x) - 1):
            row = (j - 1) * nx + i - 1
            matrix[row, row] = -2 / dx**2 - 2 / dy**2
            rhs[row] = source(x[i], y[j])
            for jj, ii, weight in (
                (j, i - 1, 1 / dx**2),
                (j, i + 1, 1 / dx**2),
                (j - 1, i, 1 / dy**2),
                (j + 1, i, 1 / dy**2),
            ):
                if ii in (0, len(x) - 1) or jj in (0, len(y) - 1):
                    rhs[row] -= weight * solution[jj, ii]
                else:
                    matrix[row, (jj - 1) * nx + ii - 1] = weight
    solution[1:-1, 1:-1] = spsolve(matrix.tocsr(), rhs).reshape(ny, nx)
    return solution


def laplacian(values, dx, dy):
    """Apply the centered discrete Laplacian on interior grid points."""
    values = np.asarray(values, float)
    if values.ndim != 2 or min(values.shape) < 3 or dx <= 0 or dy <= 0:
        raise ValueError("Require a two-dimensional grid and positive spacings")
    return (values[1:-1, 2:] - 2 * values[1:-1, 1:-1] + values[1:-1, :-2]) / dx**2 + (
        values[2:, 1:-1] - 2 * values[1:-1, 1:-1] + values[:-2, 1:-1]
    ) / dy**2


def symbolic_residual(expression, x, y):
    """Compute the exact symbolic planar Laplacian of a candidate field."""
    return sp.simplify(sp.diff(expression, x, 2) + sp.diff(expression, y, 2))


def discrete_energy(values, dx, dy):
    """Approximate the integrated squared gradient using edge differences."""
    values = np.asarray(values, float)
    if dx <= 0 or dy <= 0:
        raise ValueError("Spacings must be positive")
    return float(
        (
            np.sum(np.diff(values, axis=1) ** 2) / dx**2
            + np.sum(np.diff(values, axis=0) ** 2) / dy**2
        )
        * dx
        * dy
    )
