"""Mellin transform.

Standalone mathematical Python file, topic 112 of 200.

The forward transform returns its fundamental strip and convergence conditions.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The forward transform returns its fundamental strip and convergence conditions.


def transform(expression, variable, frequency):
    """Compute the transform and retain symbolic convergence metadata."""
    return sp.mellin_transform(expression, variable, frequency)


def inverse(transformed, frequency, variable, strip):
    """Apply the paired inverse using the same normalization convention."""
    return sp.inverse_mellin_transform(transformed, frequency, variable, strip)


def expression_only(expression, variable, frequency):
    """Extract the expression while leaving metadata available via transform."""
    result = transform(expression, variable, frequency)
    return result[0] if isinstance(result, tuple) else result


def substitute(values, expression, variable, frequency):
    """Specialize parameters after the integral transform is computed."""
    return expression_only(expression, variable, frequency).subs(
        values, simultaneous=True
    )


def numerical(arguments, expression, variable, frequency):
    """Compile the transform expression for NumPy evaluation."""
    return sp.lambdify(
        arguments, expression_only(expression, variable, frequency), "numpy"
    )


def linear_combination(expressions, weights, variable, frequency):
    """Transform a weighted combination by linearity."""
    if len(expressions) != len(weights):
        raise ValueError("Supply one weight per expression")
    result = 0
    for item, weight in zip(expressions, weights):
        result += weight * expression_only(item, variable, frequency)
    return sp.simplify(result)


def latex(expression, variable, frequency):
    """Return publication-friendly symbolic transform notation."""
    return sp.latex(expression_only(expression, variable, frequency))
