"""Leibniz integral rule.

Standalone mathematical Python file, topic 97 of 200.

Requires sufficient regularity to exchange differentiation and integration.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Requires sufficient regularity to exchange differentiation and integration.


def apply(integrand, integration_variable, parameter, lower, upper):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""

    return (
        sp.Integral(sp.diff(integrand, parameter), (integration_variable, lower, upper))
        + integrand.subs(integration_variable, upper) * sp.diff(upper, parameter)
        - integrand.subs(integration_variable, lower) * sp.diff(lower, parameter)
    )


def simplified(integrand, integration_variable, parameter, lower, upper):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(integrand, integration_variable, parameter, lower, upper))


def expanded(integrand, integration_variable, parameter, lower, upper):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(integrand, integration_variable, parameter, lower, upper))


def numerical(values, integrand, integration_variable, parameter, lower, upper):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(integrand, integration_variable, parameter, lower, upper)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, integrand, integration_variable, parameter, lower, upper):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(integrand, integration_variable, parameter, lower, upper).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(integrand, integration_variable, parameter, lower, upper):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(integrand, integration_variable, parameter, lower, upper))


def operation_count(integrand, integration_variable, parameter, lower, upper):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(
        sp.count_ops(apply(integrand, integration_variable, parameter, lower, upper))
    )
