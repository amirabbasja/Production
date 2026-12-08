"""Fourier transform.

Standalone mathematical Python file, topic 108 of 200.

Uses exp(-2*pi*i*time*frequency), the SymPy Fourier convention.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Uses exp(-2*pi*i*time*frequency), the SymPy Fourier convention.


def transform(expression, time, frequency):
    """Compute the transform and retain symbolic convergence metadata."""
    return sp.fourier_transform(expression, time, frequency, noconds=False)


def inverse(transformed, frequency, time):
    """Apply the paired inverse using the same normalization convention."""
    return sp.inverse_fourier_transform(transformed, frequency, time)


def expression_only(expression, time, frequency):
    """Extract the expression while leaving metadata available via transform."""
    result = transform(expression, time, frequency)
    return result[0] if isinstance(result, tuple) else result


def substitute(values, expression, time, frequency):
    """Specialize parameters after the integral transform is computed."""
    return expression_only(expression, time, frequency).subs(values, simultaneous=True)


def numerical(arguments, expression, time, frequency):
    """Compile the transform expression for NumPy evaluation."""
    return sp.lambdify(arguments, expression_only(expression, time, frequency), "numpy")


def linear_combination(expressions, weights, time, frequency):
    """Transform a weighted combination by linearity."""
    if len(expressions) != len(weights):
        raise ValueError("Supply one weight per expression")
    result = 0
    for item, weight in zip(expressions, weights):
        result += weight * expression_only(item, time, frequency)
    return sp.simplify(result)


def latex(expression, time, frequency):
    """Return publication-friendly symbolic transform notation."""
    return sp.latex(expression_only(expression, time, frequency))
