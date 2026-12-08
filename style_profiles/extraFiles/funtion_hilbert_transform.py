"""Hilbert transform.

Standalone mathematical Python file, topic 113 of 200.

FFT processing assumes periodic extension; endpoint discontinuities can affect the result.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# FFT processing assumes periodic extension; endpoint discontinuities can affect the
# result.


def analytic_signal(samples, axis=-1):
    """Construct a periodic discrete analytic signal through FFT masking."""
    values = np.asarray(samples)
    if np.iscomplexobj(values):
        raise ValueError("Input samples must be real")
    n = values.shape[axis]
    if n == 0:
        raise ValueError("The selected signal axis cannot be empty")
    mask = np.zeros(n)
    mask[0] = 1
    if n % 2 == 0:
        mask[n // 2] = 1
        mask[1 : n // 2] = 2
    else:
        mask[1 : (n + 1) // 2] = 2
    shape = [1] * values.ndim
    shape[axis] = n
    return np.fft.ifft(np.fft.fft(values, axis=axis) * mask.reshape(shape), axis=axis)


def transform(samples, axis=-1):
    """Return the quadrature component of the analytic signal."""
    return analytic_signal(samples, axis).imag


def envelope(samples, axis=-1):
    """Return the instantaneous amplitude."""
    return np.abs(analytic_signal(samples, axis))


def phase(samples, axis=-1):
    """Unwrap the analytic phase along the selected signal axis."""
    return np.unwrap(np.angle(analytic_signal(samples, axis)), axis=axis)


def instantaneous_frequency(samples, sample_rate=1, axis=-1):
    """Estimate frequency from adjacent unwrapped phase differences."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return np.diff(phase(samples, axis), axis=axis) * sample_rate / (2 * np.pi)


def demodulate(samples, carrier, sample_rate):
    """Remove a known complex carrier from a one-dimensional analytic signal."""
    if sample_rate <= 0 or np.asarray(samples).ndim != 1:
        raise ValueError("Require a positive sample rate and a one-dimensional signal")
    time = np.arange(len(samples)) / sample_rate
    return analytic_signal(samples) * np.exp(-2j * np.pi * carrier * time)
