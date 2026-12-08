"""Least squares formula.

Standalone mathematical Python file, topic 157 of 200.

Columns of the design must explicitly include an intercept if one is desired.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Columns of the design must explicitly include an intercept if one is desired.


class LeastSquares:
    """Fit a full design matrix using SVD-based least squares."""

    def __init__(self, design, targets, weights=None):
        self.design, self.targets = (
            np.asarray(design, float),
            np.asarray(targets, float),
        )
        if (
            self.design.ndim != 2
            or self.targets.ndim != 1
            or len(self.targets) != len(self.design)
        ):
            raise ValueError("Use a matrix design and one target per observation")
        if not len(self.targets):
            raise ValueError("At least one observation is required")
        self.weights = (
            np.ones(len(self.targets))
            if weights is None
            else np.asarray(weights, float)
        )
        if self.weights.shape != self.targets.shape or np.any(self.weights <= 0):
            raise ValueError("Weights must be positive and match the observations")
        scaled = self.design * np.sqrt(self.weights[:, None])
        target = self.targets * np.sqrt(self.weights)
        self.coefficients, _, self.rank, self.singular_values = np.linalg.lstsq(
            scaled, target, rcond=None
        )

    def predict(self, design=None):
        """Evaluate fitted responses at the original or a new design matrix."""
        design = self.design if design is None else np.asarray(design, float)
        return design @ self.coefficients

    def residuals(self):
        """Return observed minus fitted responses."""
        return self.targets - self.predict()

    def residual_sum_of_squares(self):
        """Return the weighted objective minimized by the fitted coefficients."""
        return float(np.dot(self.weights, self.residuals() ** 2))

    def covariance(self):
        """Estimate coefficient covariance under a correctly specified linear model."""
        degrees = len(self.targets) - self.rank
        if degrees <= 0 or self.rank < self.design.shape[1]:
            raise ValueError("A full-rank overdetermined design is required")
        noise = self.residual_sum_of_squares() / degrees
        gram = self.design.T @ (self.weights[:, None] * self.design)
        return noise * np.linalg.inv(gram)

    def ridge(self, penalty):
        """Return coefficients with an isotropic L2 penalty on all columns."""
        if penalty < 0:
            raise ValueError("penalty must be nonnegative")
        if penalty == 0:
            return self.coefficients.copy()
        gram = self.design.T @ (self.weights[:, None] * self.design)
        return np.linalg.solve(
            gram + penalty * np.eye(gram.shape[0]),
            self.design.T @ (self.weights * self.targets),
        )

    def condition_number(self):
        """Estimate the weighted design's spectral condition number."""
        return (
            math.inf
            if self.singular_values[-1] == 0
            else float(self.singular_values[0] / self.singular_values[-1])
        )
