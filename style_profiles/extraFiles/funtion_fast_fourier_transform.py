"""Fast Fourier transform.

Standalone mathematical Python file, topic 199 of 200.

Forward normalization is one and inverse normalization is 1/N, matching the usual NumPy convention.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Forward normalization is one and inverse normalization is 1/N, matching the usual
# NumPy convention.


def radix_two(values, inverse=False):
    """Compute an iterative radix-two Cooley–Tukey transform."""
    values = np.asarray(values, dtype=complex)
    n = values.size
    if values.ndim != 1 or n == 0 or n & (n - 1):
        raise ValueError("Signal length must be a positive power of two")
    result = values.copy()
    # In-place bit reversal places data in butterfly traversal order.
    reverse = 0
    for index in range(1, n):
        bit = n >> 1
        while reverse & bit:
            reverse ^= bit
            bit >>= 1
        reverse ^= bit
        if index < reverse:
            result[index], result[reverse] = result[reverse], result[index]
    width = 2
    sign = 1 if inverse else -1
    while width <= n:
        twiddles = np.exp(sign * 2j * np.pi * np.arange(width // 2) / width)
        for start in range(0, n, width):
            even = result[start : start + width // 2].copy()
            odd = twiddles * result[start + width // 2 : start + width]
            result[start : start + width // 2] = even + odd
            result[start + width // 2 : start + width] = even - odd
        width *= 2
    return result / n if inverse else result


def padded_transform(values):
    """Zero-pad arbitrary nonempty one-dimensional input to a radix-two length."""
    values = np.asarray(values)
    if values.ndim != 1 or not values.size:
        raise ValueError("Supply a nonempty signal")
    size = 1 << (len(values) - 1).bit_length()
    padded = np.zeros(size, dtype=complex)
    padded[: len(values)] = values
    return radix_two(padded)


def convolution(first, second):
    """Use the custom FFT for full linear convolution."""
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 1 or second.ndim != 1 or not first.size or not second.size:
        raise ValueError("Supply nonempty one-dimensional signals")
    length = len(first) + len(second) - 1
    size = 1 << (length - 1).bit_length()
    a, b = np.zeros(size, complex), np.zeros(size, complex)
    a[: len(first)], b[: len(second)] = first, second
    return np.real_if_close(
        radix_two(radix_two(a) * radix_two(b), inverse=True)[:length]
    )


def butterfly_count(size):
    """Return the number of radix-two butterflies for a valid signal length."""
    if size < 1 or size & (size - 1):
        raise ValueError("size must be a positive power of two")
    return size * (size.bit_length() - 1) // 2
