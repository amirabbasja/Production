"""Gaussian quadrature.

Standalone mathematical Python file, topic 198 of 200.

Finite-order Gaussian quadrature is exact on bounded-degree polynomials, not on every smooth function.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Finite-order Gaussian quadrature is exact on bounded-degree polynomials, not on every
# smooth function.


def nodes_weights(order, lower=-1, upper=1):
    """Map Gauss–Legendre nodes and weights to a finite interval."""
    if (
        not isinstance(order, int)
        or order < 1
        or not np.isfinite(lower)
        or not np.isfinite(upper)
    ):
        raise ValueError("Require positive order and finite endpoints")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    scale = (upper - lower) / 2
    return (upper + lower) / 2 + scale * nodes, scale * weights


def integrate(function, lower, upper, order=8):
    """Integrate using order function evaluations and unit Legendre weight."""
    nodes, weights = nodes_weights(order, lower, upper)
    values = np.asarray([function(node) for node in nodes])
    return np.tensordot(weights, values, axes=(0, 0))


def composite(function, lower, upper, panels=10, order=4):
    """Split an interval before applying a fixed-order Gaussian rule."""
    if panels < 1:
        raise ValueError("panels must be positive")
    edges = np.linspace(lower, upper, panels + 1)
    return sum(
        integrate(function, left, right, order) for left, right in zip(edges, edges[1:])
    )


def gauss_hermite(function, order=16):
    """Approximate integral(exp(-x²)*f(x), x=-infinity..infinity)."""
    if order < 1:
        raise ValueError("order must be positive")
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return np.dot(weights, [function(node) for node in nodes])


def gauss_laguerre(function, order=16):
    """Approximate integral(exp(-x)*f(x), x=0..infinity)."""
    if order < 1:
        raise ValueError("order must be positive")
    nodes, weights = np.polynomial.laguerre.laggauss(order)
    return np.dot(weights, [function(node) for node in nodes])


def normal_expectation(function, mean=0, standard_deviation=1, order=16):
    """Use Hermite quadrature for an expectation under a Gaussian law."""
    if standard_deviation <= 0:
        raise ValueError("Standard deviation must be positive")
    return gauss_hermite(
        lambda x: function(mean + np.sqrt(2) * standard_deviation * x), order
    ) / np.sqrt(np.pi)


def polynomial_exactness(order):
    """Return the maximum degree integrated exactly in exact arithmetic."""
    if order < 1:
        raise ValueError("order must be positive")
    return 2 * order - 1
