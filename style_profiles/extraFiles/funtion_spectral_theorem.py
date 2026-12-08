"""Spectral theorem.

Standalone mathematical Python file, topic 164 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Spectral theorem: keep related calculations together in this standalone file.


class HermitianSpectrum:
    """Orthonormal eigenvectors and real eigenvalues of a Hermitian matrix."""

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix)
        if self.matrix.ndim != 2 or self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("Require a square matrix")
        if not np.allclose(self.matrix, self.matrix.conj().T):
            raise ValueError("This implementation requires a Hermitian matrix")
        self.values, self.vectors = np.linalg.eigh(self.matrix)

    def reconstruct(self):
        """Form Q diag(lambda) Q conjugate transpose."""
        return (self.vectors * self.values) @ self.vectors.conj().T

    def apply_function(self, function):
        """Apply a scalar spectral function to every eigenvalue."""
        transformed = np.asarray(function(self.values))
        return (self.vectors * transformed) @ self.vectors.conj().T

    def exponential(self, time=1):
        """Compute exp(time*A) by functional calculus."""
        return self.apply_function(lambda values: np.exp(time * values))

    def power(self, exponent):
        """Use complex powers when negative eigenvalues need a complex branch."""
        return self.apply_function(lambda values: values.astype(complex) ** exponent)

    def positive_part(self):
        """Project the spectrum onto the nonnegative half-line."""
        return self.apply_function(lambda values: np.maximum(values, 0))

    def projector(self, lower, upper):
        """Project onto the eigenspaces with eigenvalues in a closed interval."""
        if lower > upper:
            raise ValueError("lower must not exceed upper")
        return self.apply_function(
            lambda values: ((values >= lower) & (values <= upper)).astype(float)
        )

    def rayleigh_quotient(self, vector):
        """Return x*Ax/(x*x), bounded by the extreme eigenvalues."""
        vector = np.asarray(vector)
        denominator = np.vdot(vector, vector)
        if vector.shape != (len(self.values),) or denominator == 0:
            raise ValueError("Use a matching nonzero vector")
        return np.vdot(vector, self.matrix @ vector) / denominator

    def residual(self):
        """Measure the Frobenius reconstruction error."""
        return float(np.linalg.norm(self.matrix - self.reconstruct()))
