"""Monte Carlo integration.

Standalone mathematical Python file, topic 200 of 200.

Finite-variance sampling is required for the usual standard error; importance proposals must cover the integrand support.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Finite-variance sampling is required for the usual standard error; importance
# proposals must cover the integrand support.


def integrate(function, bounds, samples=10000, seed=None, antithetic=False):
    """Estimate a multidimensional box integral with an uncertainty estimate.

    The callback receives shape (samples,dimensions) and returns one scalar
    value per row. Antithetic pairs count as independent sampling units.
    """
    bounds = np.asarray(bounds, float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError("Supply lower and upper limits for every dimension")
    if np.any(~np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Bounds must be finite and strictly increasing")
    if not isinstance(samples, int) or samples < 2:
        raise ValueError("At least two independent sampling units are required")
    rng = np.random.default_rng(seed)
    unit = rng.random((samples, len(bounds)))
    width = bounds[:, 1] - bounds[:, 0]
    points = bounds[:, 0] + unit * width
    values = np.asarray(function(points), float)
    if values.shape != (samples,):
        raise ValueError("The callback must return one scalar per point")
    if antithetic:
        reflected = bounds[:, 0] + (1 - unit) * width
        paired = np.asarray(function(reflected), float)
        if paired.shape != values.shape:
            raise ValueError("The callback returned an inconsistent shape")
        values = (values + paired) / 2
    if np.any(~np.isfinite(values)):
        raise ArithmeticError("Integrand returned nonfinite values")
    volume = float(np.prod(width))
    estimate = volume * float(values.mean())
    standard_error = volume * float(values.std(ddof=1)) / np.sqrt(samples)
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "sampling_units": samples,
        "function_evaluations": samples * (2 if antithetic else 1),
    }


def importance_sampling(function, sampler, density, samples=10000, seed=None):
    """Estimate an integral from draws under a positive proposal density."""
    if samples < 2:
        raise ValueError("At least two samples are required")
    points = sampler(np.random.default_rng(seed), samples)
    proposal = np.asarray(density(points), float)
    values = np.asarray(function(points), float)
    if (
        proposal.shape != (samples,)
        or values.shape != proposal.shape
        or np.any(proposal <= 0)
    ):
        raise ValueError(
            "Require scalar values and positive proposal densities per sample"
        )
    weights = values / proposal
    if np.any(~np.isfinite(weights)):
        raise ArithmeticError("Importance weights must be finite")
    return {
        "estimate": float(weights.mean()),
        "standard_error": float(weights.std(ddof=1) / np.sqrt(samples)),
    }


def normal_interval(result, coverage=0.95):
    """Build an asymptotic normal interval from an estimated standard error."""
    from scipy.stats import norm

    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0,1)")
    radius = norm.ppf((1 + coverage) / 2) * result["standard_error"]
    return result["estimate"] - radius, result["estimate"] + radius
