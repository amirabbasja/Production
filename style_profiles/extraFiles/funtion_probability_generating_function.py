"""Probability-generating function.

Standalone mathematical Python file, topic 156 of 200.

The support must consist of nonnegative integers; derivatives at one are factorial moments.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp

# The support must consist of nonnegative integers; derivatives at one are factorial
# moments.


class FiniteTransform:
    """Transform of a finite discrete probability law."""

    def __init__(self, values, probabilities):
        self.values = np.asarray(values, float)
        self.probabilities = np.asarray(probabilities, float)
        if (
            self.values.ndim != 1
            or self.values.shape != self.probabilities.shape
            or not self.values.size
        ):
            raise ValueError("Use matching nonempty support and probability vectors")
        if np.any(~np.isfinite(self.values)) or np.any(
            ~np.isfinite(self.probabilities)
        ):
            raise ValueError("Support and probabilities must be finite")
        if np.any(self.probabilities < 0) or not np.isclose(
            self.probabilities.sum(), 1
        ):
            raise ValueError("Probabilities must be normalized")
        if np.any(self.values < 0) or np.any(self.values != np.floor(self.values)):
            raise ValueError("PGF support must be nonnegative integers")
        self.values = self.values.astype(int)

    def evaluate(self, parameter):
        """Evaluate scalar or array parameters with a final support axis."""
        t = np.asarray(parameter)[..., None]
        values = self.values
        return np.sum(self.probabilities * np.power(t, values), axis=-1)

    def symbolic(self, parameter=None):
        """Build an exact symbolic expression from stored support values."""
        parameter = sp.Symbol("t") if parameter is None else parameter
        result = 0
        for raw, weight in zip(self.values, self.probabilities):
            value = sp.Integer(int(raw)) if float(raw).is_integer() else sp.Float(raw)
            result += sp.Rational(str(weight)) * parameter**value
        return result

    def derivative(self, order=1, parameter=1):
        """Differentiate symbolically and evaluate at the specified point."""
        if not isinstance(order, int) or order < 0:
            raise ValueError("order must be a nonnegative integer")
        t = sp.Symbol("t")
        return sp.diff(self.symbolic(t), t, order).subs(t, parameter)

    def raw_moment(self, order=1):
        """Compute a raw moment directly from the finite support."""
        if not isinstance(order, int) or order < 0:
            raise ValueError("order must be a nonnegative integer")
        return float(np.dot(self.probabilities, self.values**order))

    def independent_sum(self, other):
        """Construct the law of a sum by pairing independent support points."""
        values = (self.values[:, None] + other.values).ravel()
        probabilities = (self.probabilities[:, None] * other.probabilities).ravel()
        unique, inverse = np.unique(values, return_inverse=True)
        combined = np.zeros(len(unique))
        np.add.at(combined, inverse, probabilities)
        return type(self)(unique, combined)

    def sample(self, count=1000, seed=None):
        """Draw observations of the underlying law."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        return np.random.default_rng(seed).choice(
            self.values, size=count, p=self.probabilities
        )
