"""Wavelet transform.

Standalone mathematical Python file, topic 114 of 200.

This standalone implementation uses the Haar wavelet and dyadic-length signals.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# This standalone implementation uses the Haar wavelet and dyadic-length signals.


def haar_decompose(samples, levels=None):
    """Apply an orthonormal multilevel Haar transform to dyadic data."""
    current = np.asarray(samples, dtype=float)
    n = current.size
    if current.ndim != 1 or n == 0 or n & (n - 1):
        raise ValueError("Signal length must be a positive power of two")
    maximum = n.bit_length() - 1
    levels = maximum if levels is None else levels
    if not isinstance(levels, int) or not 0 <= levels <= maximum:
        raise ValueError("Invalid decomposition level")
    details = []
    for _ in range(levels):
        details.append((current[::2] - current[1::2]) / np.sqrt(2))
        current = (current[::2] + current[1::2]) / np.sqrt(2)
    return current, details


def haar_reconstruct(approximation, details):
    """Invert the decomposition without losing coefficient information."""
    current = np.asarray(approximation, dtype=float)
    for detail in reversed(details):
        detail = np.asarray(detail, dtype=float)
        if detail.shape != current.shape:
            raise ValueError("Inconsistent detail and approximation lengths")
        following = np.empty(2 * len(current))
        following[::2] = (current + detail) / np.sqrt(2)
        following[1::2] = (current - detail) / np.sqrt(2)
        current = following
    return current


def threshold(details, cutoff, soft=True):
    """Shrink wavelet details while leaving the coarse approximation intact."""
    if cutoff < 0:
        raise ValueError("cutoff must be nonnegative")
    if soft:
        return [np.sign(d) * np.maximum(np.abs(d) - cutoff, 0) for d in details]
    return [np.where(np.abs(d) >= cutoff, d, 0) for d in details]


def denoise(samples, cutoff, levels=None):
    """Decompose, threshold and reconstruct a signal."""
    approximation, details = haar_decompose(samples, levels)
    return haar_reconstruct(approximation, threshold(details, cutoff))


def energy_by_scale(samples, levels=None):
    """Return coarse and detail energies for interpreting a decomposition."""
    approximation, details = haar_decompose(samples, levels)
    return {
        "coarse": float(np.sum(approximation**2)),
        "details": [float(np.sum(detail**2)) for detail in details],
    }
