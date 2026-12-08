"""Integration by parts.

Standalone mathematical Python file, topic 95 of 200.

Returns u*v minus the remaining integral; the additive constant is omitted.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Returns u*v minus the remaining integral; the additive constant is omitted.


def apply(u, dv, variable):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""
    v = sp.integrate(dv, variable)
    return u * v - sp.Integral(v * sp.diff(u, variable), variable)


def simplified(u, dv, variable):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(u, dv, variable))


def expanded(u, dv, variable):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(u, dv, variable))


def numerical(values, u, dv, variable):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(u, dv, variable)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, u, dv, variable):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(u, dv, variable).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(u, dv, variable):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(u, dv, variable))


def operation_count(u, dv, variable):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(sp.count_ops(apply(u, dv, variable)))
