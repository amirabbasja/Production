"""L'Hôpital's rule.

Standalone mathematical Python file, topic 101 of 200.

The caller must ensure the differentiability and nonzero-denominator-derivative hypotheses hold.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# The caller must ensure the differentiability and nonzero-denominator-derivative
# hypotheses hold.


def trace(numerator, denominator, variable, point, direction="+", max_steps=8):
    """Differentiate only while the quotient has a recognized indeterminate form."""
    if max_steps < 0 or direction not in ("+", "-", "+-"):
        raise ValueError("Invalid step limit or direction")
    numerator, denominator = sp.sympify(numerator), sp.sympify(denominator)
    history = []
    for step in range(max_steps + 1):
        top = sp.limit(numerator, variable, point, dir=direction)
        bottom = sp.limit(denominator, variable, point, dir=direction)
        history.append(
            {
                "step": step,
                "numerator": numerator,
                "denominator": denominator,
                "numerator_limit": top,
                "denominator_limit": bottom,
            }
        )
        zero_form = top == 0 and bottom == 0
        infinite_form = top in (sp.oo, -sp.oo) and bottom in (sp.oo, -sp.oo)
        if not (zero_form or infinite_form):
            return {
                "limit": sp.limit(
                    numerator / denominator, variable, point, dir=direction
                ),
                "history": history,
                "exhausted": False,
            }
        if step == max_steps:
            break
        numerator = sp.diff(numerator, variable)
        denominator = sp.diff(denominator, variable)
        if denominator == 0:
            return {"limit": None, "history": history, "exhausted": True}
    return {"limit": None, "history": history, "exhausted": True}


def evaluate(numerator, denominator, variable, point, **options):
    """Return the traced result or report that the step budget was exhausted."""
    result = trace(numerator, denominator, variable, point, **options)
    if result["exhausted"]:
        raise ArithmeticError("The differentiation trace did not resolve this limit")
    return result["limit"]


def direct_limit(numerator, denominator, variable, point, direction="+"):
    """Ask the symbolic engine for the original quotient limit directly."""
    return sp.limit(numerator / denominator, variable, point, dir=direction)


def latex_trace(numerator, denominator, variable, point, **options):
    """Export each differentiated quotient for step-by-step explanation."""
    result = trace(numerator, denominator, variable, point, **options)
    return [
        sp.latex(row["numerator"] / row["denominator"]) for row in result["history"]
    ]
