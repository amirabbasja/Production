"""Cauchy integral formula.

Standalone mathematical Python file, topic 123 of 200.

The function must be holomorphic throughout a neighborhood of the circle and its interior.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The function must be holomorphic throughout a neighborhood of the circle and its
# interior.


def derivative_on_circle(function, point, radius=1, order=0, samples=1024):
    """Recover f^(order)(point) by circular trapezoidal quadrature."""
    if radius <= 0 or order < 0 or samples < 8:
        raise ValueError("Require positive radius, nonnegative order and >=8 samples")
    theta = 2 * np.pi * np.arange(samples) / samples
    values = np.asarray([function(point + radius * np.exp(1j * t)) for t in theta])
    coefficient = np.mean(values * np.exp(-1j * order * theta))
    return math.factorial(order) * coefficient / radius**order


def value_on_circle(function, point, radius=1, samples=1024):
    """Apply the zeroth-order Cauchy formula."""
    return derivative_on_circle(function, point, radius, 0, samples)


def taylor_coefficients(function, center, radius=1, degree=8, samples=1024):
    """Extract several Taylor coefficients from one set of circle samples."""
    if degree < 0 or radius <= 0 or samples <= degree:
        raise ValueError("Require positive radius and more samples than degree")
    theta = 2 * np.pi * np.arange(samples) / samples
    values = np.asarray([function(center + radius * np.exp(1j * t)) for t in theta])
    spectrum = np.fft.fft(values) / samples
    return np.array([spectrum[k] / radius**k for k in range(degree + 1)])


def contour_integral(function, center=0, radius=1, samples=1024):
    """Integrate f(z) dz counterclockwise around a circle."""
    if radius <= 0 or samples < 8:
        raise ValueError("Use a positive radius and at least eight samples")
    theta = 2 * np.pi * np.arange(samples) / samples
    offsets = radius * np.exp(1j * theta)
    values = np.asarray([function(center + offset) for offset in offsets])
    return 2j * np.pi * np.mean(values * offsets)


def refinement_estimate(function, point, radius=1, order=0, samples=128):
    """Compare two quadrature resolutions; the difference is not a rigorous bound."""
    coarse = derivative_on_circle(function, point, radius, order, samples)
    fine = derivative_on_circle(function, point, radius, order, 2 * samples)
    return {"value": fine, "refinement_difference": abs(fine - coarse)}
