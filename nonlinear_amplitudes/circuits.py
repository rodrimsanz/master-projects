"""Circuits that turn the amplitudes of a state into the diagonal of a matrix, and then
apply a polynomial to them. Method of Rattew and Rebentrost (arXiv:2309.09839).

Theorem and equation numbers are those of report.pdf.
Every function takes `prepare(wires)`, which prepares |psi> from |0...0>.
Wires: `data` (n), `copy` (n), `flag` (1), `mix` (1).
"""

import numpy as np
import pennylane as qml


def prepare_state(psi):
    """State-preparation circuit for a real vector of length 2^n."""
    psi = np.asarray(psi, dtype=float)
    return lambda wires: qml.MottonenStatePreparation(psi, wires=wires)


def w_operator(prepare, data, copy, flag, p):
    """W_p of the report (Eq. 10): H S^p C U_C H."""
    qml.Hadamard(flag)
    qml.ctrl(prepare, control=flag, control_values=0)(copy)
    for d, c in zip(data, copy):
        qml.Toffoli([flag, d, c])
    if p:
        qml.S(flag)
    qml.Hadamard(flag)


def _reflection(wires):
    """1 - 2|0...0><0...0|."""
    for w in wires:
        qml.PauliX(w)
    qml.ctrl(qml.PauliZ(wires[-1]), control=list(wires[:-1]))
    for w in wires:
        qml.PauliX(w)


def encode_report(prepare, data, copy, flag, mix, p=0):
    """Theorem 3.0.1: block encoding of diag(Re psi) for p = 0 and diag(Im psi) for p = 1.

    The ancillas are copy, flag and mix. Uses `prepare` six times.
    """
    def w():
        w_operator(prepare, data, copy, flag, p)

    def g():  # G_p = W_p R W_p^dagger Z (Eq. 11)
        qml.PauliZ(flag)
        qml.adjoint(w)()
        _reflection([*copy, flag])
        w()

    w()
    qml.Hadamard(mix)
    qml.ctrl(g, control=mix, control_values=0)()
    qml.ctrl(qml.adjoint(g), control=mix)()
    qml.Hadamard(mix)
    qml.adjoint(w)()
    for gate in (qml.PauliX, qml.PauliZ, qml.PauliX):
        gate(mix)


def encode_direct(prepare, data, copy):
    """Shorter block encoding of diag(psi), real or complex: `prepare` once, then n CNOT gates.

    <0|<j| CNOT (U|0>)|k> = delta_jk psi_k, because the CNOTs shift the copy by k. This is the
    circuit for the entry-by-entry product of two states (Holmes et al., arXiv:2112.12307).
    """
    prepare(copy)
    for d, c in zip(data, copy):
        qml.CNOT([d, c])


def transform_amplitudes(prepare, angles, data, copy, flag, mix, start=None):
    """Theorem 3.0.3: apply h(A) to |psi> itself, with A = diag(psi) and psi real.

    `angles` encode h(x) = P(x) / (4 eta x). When copy, flag and mix are found in 0, data
    holds a state with amplitudes proportional to P(psi_j). Uses `prepare` or its inverse
    once for |psi> and once per degree of h, never controlled.

    `start(wires)` replaces |psi> by another initial state (the uniform one in earlier work).
    """
    (start or prepare)(data)
    qml.Hadamard(mix)
    for k, angle in enumerate(angles[::-1]):
        if k:
            step = qml.adjoint(encode_direct) if k % 2 == 0 else encode_direct
            step(prepare, data, copy)
        # rotation by +angle or -angle, set by mix, on the subspace copy = 0
        qml.ctrl(qml.PauliX(flag), control=copy, control_values=[0] * len(copy))
        qml.IsingZZ(2 * angle, wires=[flag, mix])
        qml.ctrl(qml.PauliX(flag), control=copy, control_values=[0] * len(copy))
    qml.Hadamard(mix)


def registers(n):
    data, copy = list(range(n)), list(range(n, 2 * n))
    return data, copy, 2 * n, 2 * n + 1
