"""Lagrange interpolation formula.

Standalone mathematical Python file, topic 19 of 200.

Widely spaced high-degree nodes may exhibit the Runge phenomenon.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Widely spaced high-degree nodes may exhibit the Runge phenomenon.


class LagrangeInterpolator:
    """Barycentric interpolation with reusable nodes and weights."""

    def __init__(self, nodes, values):
        self.nodes = np.asarray(nodes, dtype=float)
        self.values = np.asarray(values, dtype=float)
        if self.nodes.ndim != 1 or self.values.shape != self.nodes.shape:
            raise ValueError("Supply equally sized one-dimensional arrays")
        if self.nodes.size == 0 or np.unique(self.nodes).size != self.nodes.size:
            raise ValueError("Nodes must be nonempty and distinct")
        difference = self.nodes[:, None] - self.nodes[None, :]
        np.fill_diagonal(difference, 1)
        self.weights = 1 / np.prod(difference, axis=1)

    def __call__(self, points):
        """Evaluate without rebuilding the interpolating polynomial."""
        points = np.asarray(points, dtype=float)
        result = np.empty(points.size)
        for index, point in enumerate(points.flat):
            matches = np.flatnonzero(point == self.nodes)
            if matches.size:
                result[index] = self.values[matches[0]]
                continue
            terms = self.weights / (point - self.nodes)
            result[index] = np.dot(terms, self.values) / np.sum(terms)
        return result.reshape(points.shape)

    def basis(self, point):
        """Return individual cardinal basis values at one point."""
        matches = np.flatnonzero(point == self.nodes)
        if matches.size:
            result = np.zeros(self.nodes.size)
            result[matches[0]] = 1
            return result
        terms = self.weights / (point - self.nodes)
        return terms / terms.sum()

    def coefficients(self):
        """Expand into descending powers; less stable than barycentric use."""
        result = np.zeros(self.nodes.size)
        for index, value in enumerate(self.values):
            basis = np.poly(np.delete(self.nodes, index))
            result += value * self.weights[index] * basis
        return result

    def derivative(self, points, order=1):
        """Differentiate the expanded polynomial analytically."""
        if order < 0:
            raise ValueError("Derivative order cannot be negative")
        return np.polyval(np.polyder(self.coefficients(), order), points)
