"""Fundamental theorem of calculus.

Standalone mathematical Python file, topic 98 of 200.

Assumes an integrable function and a valid antiderivative on the interval.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Assumes an integrable function and a valid antiderivative on the interval.


def apply(integrand, variable, lower, upper):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""
    primitive = sp.integrate(integrand, variable)
    return primitive.subs(variable, upper) - primitive.subs(variable, lower)


def simplified(integrand, variable, lower, upper):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(integrand, variable, lower, upper))


def expanded(integrand, variable, lower, upper):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(integrand, variable, lower, upper))


def numerical(values, integrand, variable, lower, upper):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(integrand, variable, lower, upper)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, integrand, variable, lower, upper):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(integrand, variable, lower, upper).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(integrand, variable, lower, upper):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(integrand, variable, lower, upper))


def operation_count(integrand, variable, lower, upper):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(sp.count_ops(apply(integrand, variable, lower, upper)))
