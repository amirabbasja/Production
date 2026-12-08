"""Inclusion–exclusion principle.

Standalone mathematical Python file, topic 128 of 200.

The general subset expansion requires exponentially many intersection values.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# The general subset expansion requires exponentially many intersection values.


def subsets(size):
    """Yield nonempty subsets as bit masks and tuples of member indices."""
    if size < 0:
        raise ValueError("size must be nonnegative")
    for mask in range(1, 1 << size):
        yield mask, tuple(index for index in range(size) if mask & (1 << index))


def union_probability(size, intersection_probability):
    """Sum supplied intersection probabilities with alternating signs."""
    result = 0
    for _, indices in subsets(size):
        value = intersection_probability(indices)
        if not 0 <= value <= 1:
            raise ValueError("Intersection probabilities must belong to [0,1]")
        result += (-1) ** (len(indices) + 1) * value
    return result


def union_cardinality(sets):
    """Compute a finite union size through explicit intersections."""
    sets = [set(value) for value in sets]
    total = 0
    for _, indices in subsets(len(sets)):
        intersection = sets[indices[0]].copy()
        for index in indices[1:]:
            intersection.intersection_update(sets[index])
        total += (-1) ** (len(indices) + 1) * len(intersection)
    return total


def bonferroni(size, intersection_probability, order):
    """Truncate inclusion–exclusion; odd orders give upper bounds."""
    if not 1 <= order <= size:
        raise ValueError("Require 1 <= order <= number of events")
    total = 0
    for _, indices in subsets(size):
        if len(indices) <= order:
            total += (-1) ** (len(indices) + 1) * intersection_probability(indices)
    return {"bound": total, "direction": "upper" if order % 2 else "lower"}


def independent_union(probabilities):
    """Use a faster complement product when independence is known."""
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Inputs must be probabilities")
    return 1 - math.prod(1 - p for p in probabilities)
