"""Cholesky decomposition.

Standalone mathematical Python file, topic 168 of 200.

Semidefinite matrices with zero eigenvalues do not admit this nonsingular Cholesky factorization.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy.linalg import solve_triangular

# Semidefinite matrices with zero eigenvalues do not admit this nonsingular Cholesky
# factorization.


class CholeskyDecomposition:
    """Factor a Hermitian positive-definite matrix as L L*."""

    def __init__(self, matrix):
        self.original = np.asarray(matrix)
        if self.original.ndim != 2 or self.original.shape[0] != self.original.shape[1]:
            raise ValueError("Require a square matrix")
        if not np.allclose(self.original, self.original.conj().T):
            raise ValueError("Matrix must be Hermitian")
        self.lower = np.linalg.cholesky(self.original)

    def solve(self, right_hand_side):
        """Apply two triangular solves using the stored factor."""
        y = solve_triangular(self.lower, right_hand_side, lower=True)
        return solve_triangular(self.lower.conj().T, y, lower=False)

    def log_determinant(self):
        """Sum logarithms of positive diagonal entries without overflow."""
        return float(2 * np.sum(np.log(np.diag(self.lower).real)))

    def reconstruct(self):
        """Return the positive-definite matrix implied by the factor."""
        return self.lower @ self.lower.conj().T

    def whiten(self, observations):
        """Whiten zero-mean observation columns by solving L y=x."""
        return solve_triangular(self.lower, observations, lower=True)

    def color(self, standardized):
        """Map independent unit-covariance columns to the target covariance."""
        return self.lower @ np.asarray(standardized)

    def sample(self, count=1000, seed=None):
        """Draw real zero-mean Gaussian rows with the stored covariance."""
        if np.iscomplexobj(self.original) or count < 0:
            raise ValueError(
                "Sampling here requires a real covariance and nonnegative count"
            )
        standard = np.random.default_rng(seed).standard_normal((len(self.lower), count))
        return self.color(standard).T

    def quadratic_form_inverse(self, vector):
        """Evaluate x* A^-1 x as the squared norm of whitened coordinates."""
        whitened = self.whiten(np.asarray(vector))
        return float(np.vdot(whitened, whitened).real)

    def inverse(self):
        """Obtain A inverse from solves against the identity."""
        return self.solve(np.eye(len(self.lower)))
