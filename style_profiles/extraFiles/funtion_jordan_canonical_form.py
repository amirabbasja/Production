"""Jordan canonical form.

Standalone mathematical Python file, topic 170 of 200.

Jordan form is numerically unstable for approximate data; exact symbolic inputs are strongly preferred.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import sympy as sp

# Jordan form is numerically unstable for approximate data; exact symbolic inputs are
# strongly preferred.


class JordanCanonicalForm:
    """Exact symbolic similarity decomposition A=P J P^-1."""

    def __init__(self, matrix):
        self.original = sp.Matrix(matrix)
        if self.original.rows != self.original.cols:
            raise ValueError("Require a square matrix")
        self.change_of_basis, self.jordan = self.original.jordan_form()

    def reconstruct(self):
        """Recover A using exact similarity multiplication."""
        return (
            self.change_of_basis * self.jordan * self.change_of_basis.inv()
        ).applyfunc(sp.simplify)

    def blocks(self):
        """Return Jordan blocks grouped in their computed order."""
        return self.jordan.get_diag_blocks()

    def eigenvalue_multiplicities(self):
        """Report exact algebraic and geometric eigenvalue multiplicities."""
        rows = []
        for value, multiplicity in self.original.eigenvals().items():
            geometric = len(
                (self.original - value * sp.eye(self.original.rows)).nullspace()
            )
            rows.append(
                {"eigenvalue": value, "algebraic": multiplicity, "geometric": geometric}
            )
        return rows

    def is_diagonalizable(self):
        """Identify whether all Jordan blocks have size one."""
        return self.jordan.is_diagonal()

    def power(self, exponent):
        """Evaluate a matrix power through its Jordan representation."""
        if not isinstance(exponent, int):
            raise ValueError("Use an integer exponent")
        return (
            self.change_of_basis * (self.jordan**exponent) * self.change_of_basis.inv()
        ).applyfunc(sp.simplify)

    def exponential(self, time=1):
        """Construct the exact exponential, including nilpotent block terms."""
        middle = (time * self.jordan).exp()
        return (self.change_of_basis * middle * self.change_of_basis.inv()).applyfunc(
            sp.simplify
        )

    def generalized_eigenspace(self, eigenvalue, order):
        """Return ker((A-lambda I)^order) for a positive chain depth."""
        if order < 1:
            raise ValueError("order must be positive")
        shifted = self.original - eigenvalue * sp.eye(self.original.rows)
        return (shifted**order).nullspace()
