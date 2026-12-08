"""Bessel function.

Standalone mathematical Python file, topic 71 of 200.

SciPy evaluates the standard first-kind and second-kind Bessel functions.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import special, integrate

# SciPy evaluates the standard first-kind and second-kind Bessel functions.


class BesselFunction:
    """Bessel J of arbitrary real order with analytic derivatives."""

    def __init__(self, order=0):
        self.order = float(order)

    def evaluate(self, x):
        """Return J_order(x); noninteger orders may require x >= 0."""
        return special.jv(self.order, np.asarray(x))

    def derivative(self, x, order=1):
        """Use recurrence-based derivatives rather than finite differences."""
        if order < 0:
            raise ValueError("Derivative order must be nonnegative")
        return special.jvp(self.order, x, n=order)

    def second_kind(self, x):
        """Return the independent solution Y_order on positive arguments."""
        if np.any(np.asarray(x) <= 0):
            raise ValueError("The real second-kind branch requires x > 0")
        return special.yv(self.order, x)

    def zeros(self, count=5):
        """Return positive zeros for a nonnegative integer order."""
        if not self.order.is_integer() or self.order < 0 or count < 1:
            raise ValueError("Use nonnegative integer order and positive count")
        return special.jn_zeros(int(self.order), count)

    def differential_residual(self, x):
        """Evaluate x²y''+xy'+(x²-order²)y using analytic derivatives."""
        x = np.asarray(x)
        return (
            x * x * self.derivative(x, 2)
            + x * self.derivative(x)
            + (x * x - self.order**2) * self.evaluate(x)
        )

    def integral(self, lower, upper):
        """Return quadrature with an estimated absolute error."""
        return integrate.quad(lambda x: float(self.evaluate(x)), lower, upper)

    def sample(self, upper=20, count=401):
        """Create a reproducible regular grid without plotting side effects."""
        if upper <= 0 or count < 2:
            raise ValueError("Require positive upper bound and at least two points")
        x = np.linspace(0, upper, count)
        return x, self.evaluate(x), self.derivative(x)
