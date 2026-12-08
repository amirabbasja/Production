"""Riemann zeta function.

Standalone mathematical Python file, topic 68 of 200.

The real analytic continuation is used, excluding the pole at one. Symbolic derivative evaluation can be slow. The numerical derivative uses a fixed 1e-5 step.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
import sympy as sp
from scipy import integrate, optimize, special

# The real analytic continuation is used, excluding the pole at one. Symbolic derivative
# evaluation can be slow. The numerical derivative uses a fixed 1e-5 step.


class RiemannZetaFunction:
    """Real-valued evaluation, local calculus and interval analysis.

    Evaluation accepts arrays. Quadrature and root finding use scalar
    callbacks and explicitly supplied finite intervals.
    """

    @staticmethod
    def _input(x):
        x = np.asarray(x, dtype=float)
        if np.any(~np.isfinite(x)):
            raise ValueError("Inputs must be finite")
        if np.any(x == 1):
            raise ValueError("Input lies outside the documented real domain")
        return x

    @classmethod
    def evaluate(cls, x):
        """Evaluate using the numerical expression for this function."""
        x = cls._input(x)
        return special.zeta(x)

    @classmethod
    def derivative(cls, x):
        """Approximate the first derivative by central differences; undefined points produce NaN."""
        x = cls._input(x)
        return (special.zeta(x + 1e-5) - special.zeta(x - 1e-5)) / 2e-5

    @classmethod
    def second_derivative(cls, x, step=None):
        """Differentiate the first derivative with a centered stencil.

        This is a numerical approximation. Choose interior points and a
        step smaller than the distance to any domain boundary or jump.
        """
        x = cls._input(x)
        if step is None:
            step = np.cbrt(np.finfo(float).eps) * np.maximum(1, np.abs(x))
        if np.any(np.asarray(step) <= 0):
            raise ValueError("step must be positive")
        return (cls.derivative(x + step) - cls.derivative(x - step)) / (2 * step)

    @classmethod
    def integrate(cls, lower, upper, tolerance=1e-9):
        """Return adaptive quadrature and its estimated absolute error."""
        cls._input([lower, upper])
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        return integrate.quad(
            lambda x: float(cls.evaluate(x)),
            lower,
            upper,
            epsabs=tolerance,
            epsrel=tolerance,
        )

    @classmethod
    def solve_level(cls, target, lower, upper, tolerance=1e-10):
        """Find a level crossing on a continuous, sign-changing bracket.

        Discontinuous functions require the caller to choose an interval
        where continuity holds; a jump is not a valid root bracket.
        """
        if lower >= upper or tolerance <= 0:
            raise ValueError("Require lower < upper and positive tolerance")
        cls._input([lower, upper])
        return optimize.brentq(
            lambda x: float(cls.evaluate(x)) - target, lower, upper, xtol=tolerance
        )

    @classmethod
    def sample(cls, lower, upper, count=201):
        """Return the abscissas, values and analytic first derivatives."""
        if count < 2 or lower >= upper:
            raise ValueError("Use an increasing interval and at least two points")
        x = np.linspace(lower, upper, count)
        return {"x": x, "value": cls.evaluate(x), "derivative": cls.derivative(x)}

    @staticmethod
    def symbolic():
        """Return a symbolic counterpart for exact algebraic manipulation."""
        x = sp.Symbol("x", real=True)
        return sp.zeta(x)

    @classmethod
    def taylor(cls, center=0, order=6):
        """Request a local symbolic series, including its remainder order."""
        if order < 1:
            raise ValueError("order must be positive")
        expression = cls.symbolic()
        x = sp.Symbol("x", real=True)
        return sp.series(expression, x, center, order)
