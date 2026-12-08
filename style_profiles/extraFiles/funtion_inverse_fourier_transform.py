"""Inverse Fourier transform.

Standalone mathematical Python file, topic 109 of 200.

Uses exp(+2*pi*i*time*frequency) in the inverse transform.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Uses exp(+2*pi*i*time*frequency) in the inverse transform.


def transform(spectrum, frequency, time):
    """Compute the transform and retain symbolic convergence metadata."""
    return sp.inverse_fourier_transform(spectrum, frequency, time, noconds=False)


def inverse(expression, time, frequency):
    """Apply the paired inverse using the same normalization convention."""
    return sp.fourier_transform(expression, time, frequency)


def expression_only(spectrum, frequency, time):
    """Extract the expression while leaving metadata available via transform."""
    result = transform(spectrum, frequency, time)
    return result[0] if isinstance(result, tuple) else result


def substitute(values, spectrum, frequency, time):
    """Specialize parameters after the integral transform is computed."""
    return expression_only(spectrum, frequency, time).subs(values, simultaneous=True)


def numerical(arguments, spectrum, frequency, time):
    """Compile the transform expression for NumPy evaluation."""
    return sp.lambdify(arguments, expression_only(spectrum, frequency, time), "numpy")


def linear_combination(expressions, weights, frequency, time):
    """Transform a weighted combination by linearity."""
    if len(expressions) != len(weights):
        raise ValueError("Supply one weight per expression")
    result = 0
    for item, weight in zip(expressions, weights):
        result += weight * expression_only(item, frequency, time)
    return sp.simplify(result)


def latex(spectrum, frequency, time):
    """Return publication-friendly symbolic transform notation."""
    return sp.latex(expression_only(spectrum, frequency, time))
