"""Polar decomposition.

Standalone mathematical Python file, topic 169 of 200.

For singular or rectangular matrices the isometric factor can be nonunique.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# For singular or rectangular matrices the isometric factor can be nonunique.


class PolarDecomposition:
    """Right polar factorization A=U H from an economy SVD."""

    def __init__(self, matrix):
        self.original = np.asarray(matrix)
        if self.original.ndim != 2 or min(self.original.shape) == 0:
            raise ValueError("Supply a nonempty rectangular matrix")
        left, singular, right = np.linalg.svd(self.original, full_matrices=False)
        self.unitary = left @ right
        self.positive = (right.conj().T * singular) @ right
        self.left_positive = (left * singular) @ left.conj().T
        self.singular_values = singular

    def reconstruct(self):
        """Recover A from its right polar factors."""
        return self.unitary @ self.positive

    def left_reconstruct(self):
        """Recover A from its left polar factors."""
        return self.left_positive @ self.unitary

    def nearest_isometry(self):
        """Return the closest orthogonal/unitary factor for square matrices."""
        if self.original.shape[0] != self.original.shape[1]:
            raise ValueError("This convenience operation requires a square matrix")
        return self.unitary.copy()

    def nearest_rotation(self):
        """Return the nearest proper real orthogonal matrix by SVD adjustment."""
        if (
            np.iscomplexobj(self.original)
            or self.original.shape[0] != self.original.shape[1]
        ):
            raise ValueError("A real square matrix is required")
        left, _, right = np.linalg.svd(self.original)
        signs = np.ones(len(left))
        signs[-1] = np.linalg.det(left @ right)
        return (left * signs) @ right

    def stretch(self, vector):
        """Apply the positive-semidefinite stretch before the isometry."""
        return self.positive @ np.asarray(vector)

    def principal_stretches(self):
        """Return nonnegative principal stretch magnitudes."""
        return self.singular_values.copy()

    def residual(self):
        """Measure reconstruction error relative to the input Frobenius norm."""
        denominator = max(np.linalg.norm(self.original), np.finfo(float).tiny)
        return float(np.linalg.norm(self.original - self.reconstruct()) / denominator)
