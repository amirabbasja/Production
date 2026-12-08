"""QR decomposition.

Standalone mathematical Python file, topic 167 of 200.

Least-squares solving and column-space interpretation require full column rank.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Least-squares solving and column-space interpretation require full column rank.


class QRDecomposition:
    """Householder QR for a real or complex tall matrix."""

    def __init__(self, matrix):
        self.original = np.asarray(matrix)
        if self.original.ndim != 2 or self.original.shape[0] < self.original.shape[1]:
            raise ValueError("Require a matrix with rows >= columns")
        self.q, self.r = np.linalg.qr(self.original, mode="reduced")

    def reconstruct(self):
        """Multiply the orthonormal and triangular factors."""
        return self.q @ self.r

    def solve(self, right_hand_side):
        """Solve a full-column-rank least-squares problem through R."""
        rhs = np.asarray(right_hand_side)
        if rhs.shape[0] != self.original.shape[0]:
            raise ValueError("Right-hand-side rows must match the original matrix")
        return np.linalg.solve(self.r, self.q.conj().T @ rhs)

    def column_projector(self):
        """Project onto the Q span; equals col(A) for full column rank."""
        return self.q @ self.q.conj().T

    def orthogonal_residual(self, right_hand_side):
        """Return the component perpendicular to the columns of Q."""
        rhs = np.asarray(right_hand_side)
        return rhs - self.q @ (self.q.conj().T @ rhs)

    def orthogonality_error(self):
        """Measure how close Q conjugate transpose Q is to the identity."""
        return float(np.linalg.norm(self.q.conj().T @ self.q - np.eye(self.q.shape[1])))

    def determinant(self):
        """Combine det(Q) with the triangular product for square matrices."""
        if self.original.shape[0] != self.original.shape[1]:
            raise ValueError("Only square matrices have a determinant")
        return np.linalg.det(self.q) * np.prod(np.diag(self.r))

    def covariance_factor(self):
        """Return (A* A)^-1 through R without forming the Gram matrix."""
        inverse_r = np.linalg.solve(self.r, np.eye(len(self.r)))
        return inverse_r @ inverse_r.conj().T
