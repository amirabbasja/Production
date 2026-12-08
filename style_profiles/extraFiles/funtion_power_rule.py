"""Power rule.

Standalone mathematical Python file, topic 94 of 200.

The power is treated as independent of the differentiation variable.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The power is treated as independent of the differentiation variable.


def apply(power, variable):
    """Construct the rule explicitly, keeping symbolic intermediate steps."""

    return power * variable ** (power - 1)


def simplified(power, variable):
    """Simplify the expression produced by the mathematical rule."""
    return sp.simplify(apply(power, variable))


def expanded(power, variable):
    """Expand products and powers for coefficient inspection."""
    return sp.expand(apply(power, variable))


def numerical(values, power, variable):
    """Substitute a symbol-to-value mapping and evaluate numerically."""
    result = apply(power, variable)
    return sp.N(result.subs(values, simultaneous=True).doit())


def as_callable(arguments, power, variable):
    """Compile the resulting expression to a NumPy-compatible callable."""
    result = apply(power, variable).doit()
    return sp.lambdify(arguments, result, modules="numpy")


def latex(power, variable):
    """Render the unsimplified rule result as mathematical LaTeX."""
    return sp.latex(apply(power, variable))


def operation_count(power, variable):
    """Estimate symbolic expression size before expensive numerical use."""
    return int(sp.count_ops(apply(power, variable)))
