"""Chain rule.

Standalone mathematical Python file, topic 91 of 200.

outer_variable is a dummy symbol representing the argument of the outer function.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# outer_variable is a dummy symbol representing the argument of the outer function.


def apply(outer, inner, outer_variable, variable):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""

    return sp.diff(outer, outer_variable).subs(outer_variable, inner) * sp.diff(
        inner, variable
    )


def simplified(outer, inner, outer_variable, variable):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(outer, inner, outer_variable, variable))


def expanded(outer, inner, outer_variable, variable):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(outer, inner, outer_variable, variable))


def numerical(values, outer, inner, outer_variable, variable):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(outer, inner, outer_variable, variable)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, outer, inner, outer_variable, variable):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(outer, inner, outer_variable, variable).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(outer, inner, outer_variable, variable):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(outer, inner, outer_variable, variable))


def operation_count(outer, inner, outer_variable, variable):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(sp.count_ops(apply(outer, inner, outer_variable, variable)))
