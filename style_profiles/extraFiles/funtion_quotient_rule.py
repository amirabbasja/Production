"""Quotient rule.

Standalone mathematical Python file, topic 93 of 200.

The derivative is valid wherever the original denominator is nonzero.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The derivative is valid wherever the original denominator is nonzero.


def apply(numerator, denominator, variable):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""
    if sp.sympify(denominator) == 0:
        raise ValueError("The denominator cannot be identically zero")
    return (
        sp.diff(numerator, variable) * denominator
        - numerator * sp.diff(denominator, variable)
    ) / denominator**2


def simplified(numerator, denominator, variable):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(numerator, denominator, variable))


def expanded(numerator, denominator, variable):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(numerator, denominator, variable))


def numerical(values, numerator, denominator, variable):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(numerator, denominator, variable)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, numerator, denominator, variable):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(numerator, denominator, variable).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(numerator, denominator, variable):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(numerator, denominator, variable))


def operation_count(numerator, denominator, variable):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(sp.count_ops(apply(numerator, denominator, variable)))
