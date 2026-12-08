"""LU decomposition.

Standalone mathematical Python file, topic 166 of 200.

Partial pivoting improves stability but does not eliminate every possible growth-factor issue.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Partial pivoting improves stability but does not eliminate every possible growth-
# factor issue.


class LUDecomposition:
    """Partial-pivoting LU factorization satisfying P*A=L*U."""

    def __init__(self, matrix):
        self.original = np.asarray(
            matrix, dtype=np.result_type(np.asarray(matrix).dtype, float)
        )
        if self.original.ndim != 2 or self.original.shape[0] != self.original.shape[1]:
            raise ValueError("Require a square matrix")
        n = len(self.original)
        self.p, self.l, self.u = (
            np.eye(n),
            np.eye(n, dtype=self.original.dtype),
            self.original.copy(),
        )
        self.swaps = 0
        for k in range(n):
            pivot = k + int(np.argmax(np.abs(self.u[k:, k])))
            if self.u[pivot, k] == 0:
                raise np.linalg.LinAlgError("Singular matrix")
            if pivot != k:
                self.u[[k, pivot]] = self.u[[pivot, k]]
                self.p[[k, pivot]] = self.p[[pivot, k]]
                self.l[[k, pivot], :k] = self.l[[pivot, k], :k]
                self.swaps += 1
            for row in range(k + 1, n):
                self.l[row, k] = self.u[row, k] / self.u[k, k]
                self.u[row, k:] -= self.l[row, k] * self.u[k, k:]
                self.u[row, k] = 0

    def solve(self, rhs):
        """Perform forward and backward triangular substitution."""
        rhs = np.asarray(rhs)
        if rhs.shape != (len(self.u),):
            raise ValueError("Supply a matching right-hand-side vector")
        y = np.asarray(self.p @ rhs, dtype=np.result_type(rhs, self.u))
        for row in range(len(y)):
            y[row] -= self.l[row, :row] @ y[:row]
        x = y.copy()
        for row in range(len(x) - 1, -1, -1):
            x[row] = (y[row] - self.u[row, row + 1 :] @ x[row + 1 :]) / self.u[row, row]
        return x

    def determinant(self):
        """Account for pivot parity when multiplying diagonal pivots."""
        return (-1) ** self.swaps * np.prod(np.diag(self.u))

    def inverse(self):
        """Solve once per identity column using the existing factors."""
        return np.column_stack([self.solve(column) for column in np.eye(len(self.u))])

    def reconstruct(self):
        """Undo the row permutation to recover the original matrix."""
        return self.p.T @ self.l @ self.u

    def residual(self):
        """Return a Frobenius norm of the factorization discrepancy."""
        return float(np.linalg.norm(self.original - self.reconstruct()))
