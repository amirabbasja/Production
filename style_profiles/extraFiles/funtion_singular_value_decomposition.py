"""Singular value decomposition.

Standalone mathematical Python file, topic 165 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Singular value decomposition: keep related calculations together in this standalone
# file.


class SingularValueDecomposition:
    """Economy-size SVD for real or complex rectangular matrices."""

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix)
        if self.matrix.ndim != 2 or min(self.matrix.shape) == 0:
            raise ValueError("Supply a nonempty matrix")
        self.u, self.s, self.vh = np.linalg.svd(self.matrix, full_matrices=False)

    def reconstruct(self, rank=None):
        """Return a full or truncated best rank-k Frobenius approximation."""
        rank = len(self.s) if rank is None else rank
        if not 0 <= rank <= len(self.s):
            raise ValueError("Invalid truncation rank")
        return (self.u[:, :rank] * self.s[:rank]) @ self.vh[:rank]

    def pseudoinverse(self, tolerance=None):
        """Invert only singular values above a caller-controlled threshold."""
        tolerance = (
            max(self.matrix.shape) * np.finfo(float).eps * self.s[0]
            if tolerance is None
            else tolerance
        )
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        reciprocal = np.divide(
            1, self.s, out=np.zeros_like(self.s), where=self.s > tolerance
        )
        return (self.vh.conj().T * reciprocal) @ self.u.conj().T

    def solve(self, right_hand_side, tolerance=None):
        """Return the minimum-norm least-squares solution."""
        return self.pseudoinverse(tolerance) @ np.asarray(right_hand_side)

    def explained_energy(self):
        """Return cumulative fractions of squared singular values."""
        total = np.sum(self.s**2)
        return np.cumsum(self.s**2) / total if total else np.zeros_like(self.s)

    def rank_for_energy(self, fraction=0.99):
        """Choose the smallest rank retaining a target energy fraction."""
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0,1]")
        if np.all(self.s == 0):
            return 0
        return min(
            len(self.s), int(np.searchsorted(self.explained_energy(), fraction)) + 1
        )

    def truncation_error(self, rank):
        """Return the theoretical Frobenius norm of the discarded tail."""
        if not 0 <= rank <= len(self.s):
            raise ValueError("Invalid rank")
        return float(np.linalg.norm(self.s[rank:]))

    def nuclear_norm(self):
        """Sum singular values, giving the matrix nuclear norm."""
        return float(self.s.sum())
