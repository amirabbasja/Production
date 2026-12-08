"""AKS primality test.

Standalone mathematical Python file, topic 177 of 200.

This educational AKS implementation is deterministic but extremely slow; cyclic polynomial multiplication is quadratic in r.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import math

import numpy as np

# This educational AKS implementation is deterministic but extremely slow; cyclic
# polynomial multiplication is quadratic in r.


def integer_root(number, exponent):
    """Compute floor(number**(1/exponent)) without floating-point rounding."""
    low, high = 0, 1 << ((number.bit_length() + exponent - 1) // exponent)
    while low < high:
        middle = (low + high + 1) // 2
        if middle**exponent <= number:
            low = middle
        else:
            high = middle - 1
    return low


def perfect_power(number):
    """Detect a representation a**b with a>1 and b>1."""
    for exponent in range(2, number.bit_length() + 1):
        root = integer_root(number, exponent)
        if root > 1 and root**exponent == number:
            return root, exponent
    return None


def totient(number):
    """Compute Euler's phi by elementary trial factorization."""
    result, remainder, divisor = number, number, 2
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            result -= result // divisor
            while remainder % divisor == 0:
                remainder //= divisor
        divisor += 1
    return result - result // remainder if remainder > 1 else result


def cyclic_multiply(first, second, modulus):
    """Multiply modulo x**r-1 and the integer modulus."""
    size = len(first)
    result = [0] * size
    for i, a in enumerate(first):
        if a:
            for j, b in enumerate(second):
                result[(i + j) % size] = (result[(i + j) % size] + a * b) % modulus
    return result


def polynomial_congruence(number, r, constant):
    """Check (x+a)**n=x**n+a in (Z/nZ)[x]/(x**r-1)."""
    base = [0] * r
    base[0], base[1 % r] = constant % number, 1
    result = [1] + [0] * (r - 1)
    exponent = number
    while exponent:
        if exponent & 1:
            result = cyclic_multiply(result, base, number)
        base = cyclic_multiply(base, base, number)
        exponent //= 2
    expected = [0] * r
    expected[0] = constant % number
    expected[number % r] = (expected[number % r] + 1) % number
    return result == expected


def is_prime(number):
    """Run deterministic AKS with conservative integer logarithm bounds."""
    if not isinstance(number, int):
        raise ValueError("Candidate must be an integer")
    if number < 2:
        return False
    if perfect_power(number):
        return False
    # bit_length is an upper bound for log2(n); conservative bounds are safe.
    logarithm = number.bit_length()
    order_bound = logarithm**2
    r = 2
    while True:
        if math.gcd(number, r) == 1:
            residue = 1
            for _ in range(order_bound):
                residue = residue * number % r
                if residue == 1:
                    break
            else:
                break
        r += 1
    for candidate in range(2, min(r, number - 1) + 1):
        if 1 < math.gcd(candidate, number) < number:
            return False
    if number <= r:
        return True
    limit = (math.isqrt(totient(r)) + 1) * logarithm
    return all(polynomial_congruence(number, r, a) for a in range(1, limit + 1))
