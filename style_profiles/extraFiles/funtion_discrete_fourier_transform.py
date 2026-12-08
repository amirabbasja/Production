"""Discrete Fourier transform.

Standalone mathematical Python file, topic 110 of 200.

The forward DFT is unnormalized; the inverse carries the factor 1/N.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The forward DFT is unnormalized; the inverse carries the factor 1/N.


def transform(values, inverse=False):
    """Evaluate the dense DFT in O(N²) arithmetic operations."""
    values = np.asarray(values, dtype=complex)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Supply a nonempty one-dimensional signal")
    n = values.size
    sign = 1 if inverse else -1
    matrix = np.exp(sign * 2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n)
    result = matrix @ values
    return result / n if inverse else result


def matrix(size, unitary=False):
    """Construct the forward transform matrix explicitly."""
    if size < 1:
        raise ValueError("size must be positive")
    result = np.exp(-2j * np.pi * np.outer(np.arange(size), np.arange(size)) / size)
    return result / np.sqrt(size) if unitary else result


def frequencies(size, spacing=1):
    """Return signed frequencies matching the unshifted DFT bins."""
    if size < 1 or spacing <= 0:
        raise ValueError("Require positive size and sample spacing")
    indices = np.arange(size)
    indices = np.where(indices < (size + 1) // 2, indices, indices - size)
    return indices / (size * spacing)


def circular_convolution(first, second):
    """Apply the circular convolution theorem with the dense transform."""
    if len(first) != len(second):
        raise ValueError("Signals must have equal lengths")
    return transform(transform(first) * transform(second), inverse=True)


def spectrum(values, spacing=1):
    """Return frequencies, amplitudes and phases with explicit normalization."""
    transformed = transform(values)
    return {
        "frequency": frequencies(len(values), spacing),
        "amplitude": np.abs(transformed) / len(values),
        "phase": np.angle(transformed),
    }


def shift(values):
    """Move negative-frequency bins to the beginning of a spectrum."""
    return np.roll(np.asarray(values), len(values) // 2)
