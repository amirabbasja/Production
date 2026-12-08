"""Integration by substitution.

Standalone mathematical Python file, topic 96 of 200.

Returns the transformed integrand, including the signed Jacobian in one dimension.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Returns the transformed integrand, including the signed Jacobian in one dimension.


def apply(integrand, original_variable, substitution, variable):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""

    return sp.sympify(integrand).subs(original_variable, substitution) * sp.diff(
        substitution, variable
    )


def simplified(integrand, original_variable, substitution, variable):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(integrand, original_variable, substitution, variable))


def expanded(integrand, original_variable, substitution, variable):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(integrand, original_variable, substitution, variable))


def numerical(values, integrand, original_variable, substitution, variable):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(integrand, original_variable, substitution, variable)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, integrand, original_variable, substitution, variable):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(integrand, original_variable, substitution, variable).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(integrand, original_variable, substitution, variable):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(integrand, original_variable, substitution, variable))


def operation_count(integrand, original_variable, substitution, variable):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(
        sp.count_ops(apply(integrand, original_variable, substitution, variable))
    )
