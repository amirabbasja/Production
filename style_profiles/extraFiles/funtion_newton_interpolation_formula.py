"""Newton interpolation formula.

Standalone mathematical Python file, topic 20 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Newton interpolation formula: keep related calculations together in this standalone
# file.


class NewtonInterpolator:
    """Divided differences with incremental insertion of new observations."""

    def __init__(self, nodes, values):
        self.nodes = list(map(float, nodes))
        values = list(map(float, values))
        if not self.nodes or len(values) != len(self.nodes):
            raise ValueError("Nodes and values must have the same nonzero length")
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("Repeated nodes require Hermite interpolation")
        self.divided = values.copy()
        for order in range(1, len(values)):
            for index in range(len(values) - 1, order - 1, -1):
                numerator = self.divided[index] - self.divided[index - 1]
                denominator = self.nodes[index] - self.nodes[index - order]
                self.divided[index] = numerator / denominator

    def __call__(self, points):
        """Use nested multiplication in the Newton basis."""
        points = np.asarray(points, dtype=float)
        result = np.full_like(points, self.divided[-1])
        for index in range(len(self.divided) - 2, -1, -1):
            result = self.divided[index] + (points - self.nodes[index]) * result
        return result

    def append(self, node, value):
        """Extend without rebuilding all divided differences."""
        if node in self.nodes:
            raise ValueError("The new node must be distinct")
        denominator = math.prod(node - old for old in self.nodes)
        coefficient = (value - float(self(node))) / denominator
        self.nodes.append(float(node))
        self.divided.append(float(coefficient))
        return self

    def coefficients(self):
        """Convert the nested representation into descending powers."""
        result = np.array([self.divided[-1]])
        for index in range(len(self.divided) - 2, -1, -1):
            result = np.polymul(result, [1, -self.nodes[index]])
            result[-1] += self.divided[index]
        return result

    def integrate(self, lower, upper):
        """Integrate the interpolating polynomial exactly up to rounding."""
        primitive = np.polyint(self.coefficients())
        return np.polyval(primitive, upper) - np.polyval(primitive, lower)
