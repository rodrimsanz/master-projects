"""Permanents, computed classically, and what they say about a graph."""

import itertools

import numpy as np


def permanent(matrix):
    """Glynn's formula with a Gray code: about n 2^(n-1) products for an n x n matrix."""
    a = np.asarray(matrix)
    n = len(a)
    if n == 0:
        return 1.0
    row = a.sum(axis=0).astype(complex if np.iscomplexobj(a) else float)
    total, sign, code = np.prod(row), 1, 0
    for step in range(1, 2 ** (n - 1)):
        bit = (step & -step).bit_length() - 1  # the only sign that changes
        code ^= 1 << bit
        row += -2 * a[bit + 1] if code >> bit & 1 else 2 * a[bit + 1]
        sign = -sign
        total += sign * np.prod(row)
    return total / 2 ** (n - 1)


def permanent_by_definition(matrix):
    """Sum over all permutations. Only to check the fast version."""
    a = np.asarray(matrix)
    n = len(a)
    return sum(np.prod(a[range(n), list(p)]) for p in itertools.permutations(range(n)))


def permanental_polynomial(matrix):
    """Coefficients of Per(x I - A), lowest power first, from n + 1 evaluations."""
    n = len(matrix)
    x = np.cos(np.pi * (np.arange(n + 1) + 0.5) / (n + 1)) * (n + 1) / 2
    values = [permanent(v * np.eye(n) - matrix) for v in x]
    return np.linalg.solve(np.vander(x, increasing=True), values)


def perfect_matchings(graph):
    """Number of perfect matchings, counted one by one."""
    nodes = sorted(graph)

    def count(free):
        if not free:
            return 1
        first, rest = free[0], free[1:]
        return sum(count([v for v in rest if v != u]) for u in rest if graph.has_edge(first, u))

    return count(nodes)
