"""Convolution theorem.

Standalone mathematical Python file, topic 115 of 200.

The regularized inverse solves a periodic problem and is not exact linear deconvolution.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The regularized inverse solves a periodic problem and is not exact linear
# deconvolution.


def linear_convolution(first, second):
    """Compute full linear convolution with zero-padding to prevent aliasing."""
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or second.ndim != 1 or not first.size or not second.size:
        raise ValueError("Use nonempty one-dimensional signals")
    size = len(first) + len(second) - 1
    fft_size = 1 << (size - 1).bit_length()
    result = np.fft.ifft(np.fft.fft(first, fft_size) * np.fft.fft(second, fft_size))[
        :size
    ]
    return np.real_if_close(result)


def circular_convolution(first, second):
    """Compute periodic convolution for equal-length arrays."""
    if len(first) != len(second) or len(first) == 0:
        raise ValueError("Signals must have equal nonzero lengths")
    return np.real_if_close(np.fft.ifft(np.fft.fft(first) * np.fft.fft(second)))


def correlation(first, second):
    """Return full cross-correlation with conjugation of the second signal."""
    return linear_convolution(first, np.conj(np.asarray(second)[::-1]))


def filter_same(samples, kernel):
    """Center a full convolution and retain the input signal length."""
    full = linear_convolution(samples, kernel)
    start = (len(kernel) - 1) // 2
    return full[start : start + len(samples)]


def deconvolve(observed, kernel, regularization=1e-6):
    """Perform regularized circular deconvolution at the observation length."""
    if regularization <= 0 or len(kernel) > len(observed):
        raise ValueError("Require positive regularization and a fitting kernel")
    h = np.fft.fft(kernel, len(observed))
    y = np.fft.fft(observed)
    result = np.fft.ifft(np.conj(h) * y / (np.abs(h) ** 2 + regularization))
    return np.real_if_close(result)
