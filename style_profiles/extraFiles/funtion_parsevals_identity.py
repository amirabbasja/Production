"""Parseval's identity.

Standalone mathematical Python file, topic 116 of 200.

Energy here is a discrete sum; physical time-integral units require a sample-spacing factor.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Energy here is a discrete sum; physical time-integral units require a sample-spacing
# factor.


def time_energy(samples):
    """Sum squared magnitudes, allowing real or complex samples."""
    values = np.asarray(samples)
    if values.size == 0:
        raise ValueError("Signal cannot be empty")
    return float(np.sum(np.abs(values) ** 2))


def frequency_energy(samples):
    """Apply the 1/N factor for NumPy's unnormalized forward FFT."""
    values = np.asarray(samples)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Supply a nonempty one-dimensional signal")
    return float(np.sum(np.abs(np.fft.fft(values)) ** 2) / values.size)


def inner_products(first, second):
    """Return corresponding time-domain and frequency-domain inner products."""
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or first.shape != second.shape or not first.size:
        raise ValueError("Use equal, nonempty one-dimensional signals")
    return np.vdot(first, second), np.vdot(np.fft.fft(first), np.fft.fft(second)) / len(
        first
    )


def energy_report(samples):
    """Expose both energies and the relative floating-point discrepancy."""
    time = time_energy(samples)
    frequency = frequency_energy(samples)
    return {
        "time_energy": time,
        "frequency_energy": frequency,
        "relative_discrepancy": abs(time - frequency) / max(time, np.finfo(float).tiny),
    }


def band_energy(samples, mask):
    """Measure energy contained in a selected set of full-spectrum bins."""
    values = np.asarray(samples)
    mask = np.asarray(mask, dtype=bool)
    if values.ndim != 1 or values.shape != mask.shape or not values.size:
        raise ValueError("Mask must match a nonempty one-dimensional signal")
    return float(np.sum(np.abs(np.fft.fft(values)[mask]) ** 2) / len(values))


def normalized_spectrum(samples):
    """Return per-bin energy fractions; the all-zero signal gives zeros."""
    energy = np.abs(np.fft.fft(samples)) ** 2
    total = energy.sum()
    return energy / total if total else np.zeros_like(energy)
