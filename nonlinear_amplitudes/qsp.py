"""Phase angles that make a quantum circuit apply a chosen polynomial.

Quantum signal processing interleaves a fixed rotation that depends on x with rotations
by free angles. The angles below are for symmetric sequences and are found with the
fixed-point iteration of Dong, Lin, Ni and Wang (arXiv:2209.10162, Algorithm 1).
"""

import numpy as np
from numpy.polynomial import chebyshev


def chebyshev_fit(f, degree, parity):
    """Chebyshev coefficients of f on [-1, 1], keeping only the given parity (0 or 1)."""
    c = chebyshev.chebinterpolate(f, degree)
    c[1 - parity :: 2] = 0
    return c


def sequence_value(angles, x):
    """<0| e^{i a_0 Z} W(x) e^{i a_1 Z} ... W(x) e^{i a_d Z} |0>, W(x) = e^{i arccos(x) X}."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s = 1j * np.sqrt(np.clip(1 - x**2, 0, None))
    top, bottom = np.full(x.shape, np.exp(1j * angles[0])), np.zeros(x.shape, complex)
    for a in angles[1:]:
        top, bottom = (top * x + bottom * s) * np.exp(1j * a), (top * s + bottom * x) * np.exp(-1j * a)
    return top


def qsp_angles(coefficients, tol=1e-12, max_iter=500):
    """Angles a_0 ... a_d such that Im(sequence_value) is the given Chebyshev series.

    The series must have definite parity. The iteration is proven to converge when the
    absolute values of the coefficients add up to less than 0.86.
    """
    c = np.trim_zeros(np.asarray(coefficients, dtype=float), "b")
    degree = len(c) - 1
    parity = degree % 2
    if np.any(c[1 - parity :: 2]):
        raise ValueError("the polynomial must be even or odd")
    target = c[parity::2]
    # the values on these nodes fix all the coefficients of a series of this parity
    nodes = np.cos(np.pi * (np.arange(2 * degree + 2) + 0.5) / (2 * degree + 2))

    half = np.zeros_like(target)  # independent angles, from the centre outwards
    for _ in range(max_iter):
        values = sequence_value(_unfold(half, degree), nodes).imag
        found = chebyshev.chebfit(nodes, values, degree)[parity::2]
        half = half - (found - target) / 2
        if np.abs(found - target).max() < tol:
            return _unfold(half, degree)
    raise RuntimeError("the iteration did not converge: scale the polynomial down")


def _unfold(half, degree):
    """Symmetric list of degree + 1 angles from its independent half."""
    if degree % 2:
        return np.concatenate([half[::-1], half])
    return np.concatenate([half[:0:-1], [2 * half[0]], half[1:]])


def circuit_angles(angles):
    """The same sequence written for a block encoding, with the polynomial in the real part.

    A block encoding acts as a reflection [[x, s], [s, -x]] instead of as W(x).
    """
    a = np.array(angles, dtype=float)
    degree = len(a) - 1
    a -= np.pi / 2
    a[0] += np.pi / 4 + degree * np.pi / 2 - np.pi / 2
    a[-1] += np.pi / 4
    return a
