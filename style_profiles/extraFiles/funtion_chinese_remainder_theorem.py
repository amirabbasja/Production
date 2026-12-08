"""Chinese remainder theorem.

Standalone mathematical Python file, topic 180 of 200.

Functions preserve the mathematical conventions documented in their docstrings.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# Chinese remainder theorem: keep related calculations together in this standalone file.


def merge(first_residue, first_modulus, second_residue, second_modulus):
    """Merge two possibly noncoprime congruences into one canonical residue."""
    if first_modulus < 1 or second_modulus < 1:
        raise ValueError("Moduli must be positive")
    common = math.gcd(first_modulus, second_modulus)
    difference = second_residue - first_residue
    if difference % common:
        raise ValueError("The two congruences are inconsistent")
    reduced = second_modulus // common
    inverse = pow(first_modulus // common, -1, reduced) if reduced > 1 else 0
    multiplier = (difference // common * inverse) % reduced
    modulus = first_modulus * reduced
    return (first_residue + first_modulus * multiplier) % modulus, modulus


def solve(residues, moduli):
    """Fold congruences while retaining the least common multiple modulus."""
    residues, moduli = list(residues), list(moduli)
    if len(residues) != len(moduli):
        raise ValueError("One residue is required per modulus")
    current, modulus = 0, 1
    for residue, next_modulus in zip(residues, moduli):
        if not isinstance(residue, int) or not isinstance(next_modulus, int):
            raise ValueError("Congruences require integer residues and moduli")
        current, modulus = merge(current, modulus, residue, next_modulus)
    return current, modulus


def coprime_basis(moduli):
    """Build reconstruction coefficients for pairwise coprime moduli."""
    moduli = list(moduli)
    if any(modulus < 2 for modulus in moduli):
        raise ValueError("Basis moduli must exceed one")
    product = math.prod(moduli)
    basis = []
    for modulus in moduli:
        partial = product // modulus
        basis.append(partial * pow(partial, -1, modulus) % product)
    return basis, product


def balanced_solution(residues, moduli):
    """Choose the representative closest to zero from the solution class."""
    residue, modulus = solve(residues, moduli)
    return residue - modulus if 2 * residue > modulus else residue, modulus


def solution_sequence(residues, moduli, count=10):
    """Generate successive nonnegative solutions of a congruence system."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    residue, modulus = solve(residues, moduli)
    return [residue + k * modulus for k in range(count)]
