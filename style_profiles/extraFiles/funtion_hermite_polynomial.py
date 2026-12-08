"""Hermite polynomial.

Standalone mathematical Python file, topic 74 of 200.

Physicists' Hermite convention, orthogonal with exp(-x²) on the real line.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import integrate

# Physicists' Hermite convention, orthogonal with exp(-x²) on the real line.


class OrthogonalPolynomial:
    """A single polynomial with exact coefficient-based calculus."""

    def __init__(self, degree):
        if not isinstance(degree, int) or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        self.degree = degree
        self.polynomial = np.polynomial.Hermite.basis(degree)

    def evaluate(self, x):
        """Evaluate in the native orthogonal basis."""
        return self.polynomial(np.asarray(x))

    def derivative(self, x, order=1):
        """Differentiate coefficients before numerical evaluation."""
        if order < 0:
            raise ValueError("order must be nonnegative")
        return self.polynomial.deriv(order)(x)

    def integrate(self, lower, upper):
        """Integrate the polynomial without a quadrature approximation."""
        primitive = self.polynomial.integ()
        return primitive(upper) - primitive(lower)

    def roots(self):
        """Return all polynomial roots using the native companion matrix."""
        return self.polynomial.roots()

    def monomial_coefficients(self):
        """Return coefficients in ascending monomial order."""
        return self.polynomial.convert(kind=np.polynomial.Polynomial).coef

    @staticmethod
    def weight(x):
        """Return the conventional orthogonality weight."""
        x = np.asarray(x)
        return np.exp(-x * x)

    def inner_product(self, other_degree):
        """Numerically integrate the weighted product over its full domain."""
        other = type(self)(other_degree)
        callback = lambda x: float(
            self.evaluate(x) * other.evaluate(x) * self.weight(x)
        )
        return integrate.quad(callback, -np.inf, np.inf, epsabs=1e-9)

    def normalized(self, x):
        """Divide by the square root of the weighted squared norm."""
        norm, _ = self.inner_product(self.degree)
        return self.evaluate(x) / np.sqrt(norm)
