"""Product rule.

Standalone mathematical Python file, topic 92 of 200.

The expanded derivative is retained before optional simplification.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The expanded derivative is retained before optional simplification.


def apply(first, second, variable):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""

    return sp.diff(first, variable) * second + first * sp.diff(second, variable)


def simplified(first, second, variable):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(first, second, variable))


def expanded(first, second, variable):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(first, second, variable))


def numerical(values, first, second, variable):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(first, second, variable)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, first, second, variable):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(first, second, variable).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(first, second, variable):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(first, second, variable))


def operation_count(first, second, variable):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(sp.count_ops(apply(first, second, variable)))
