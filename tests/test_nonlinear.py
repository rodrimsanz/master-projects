import numpy as np
import pennylane as qml
import pytest
from numpy.polynomial import chebyshev

from nonlinear_amplitudes.circuits import (encode_direct, encode_report, prepare_state, registers,
                                           transform_amplitudes)
from nonlinear_amplitudes.qsp import chebyshev_fit, circuit_angles, qsp_angles, sequence_value
from nonlinear_amplitudes.transform import (apply_function, degree_needed, exact_output, queries,
                                            random_state, success_importance, success_uniform, tanh_taylor)


def top_left_block(circuit, n, wires):
    matrix = qml.matrix(circuit, wire_order=range(wires))()
    return matrix.reshape(2**n, -1, 2**n, 2 ** (wires - n))[:, 0, :, 0]


@pytest.mark.parametrize("n", [1, 2])
def test_circuit_of_the_report_encodes_the_amplitudes(n):
    psi = random_state(n, seed=n)
    data, copy, flag, mix = registers(n)
    for p, part in ((0, psi), (1, 0 * psi)):
        block = top_left_block(lambda: encode_report(prepare_state(psi), data, copy, flag, mix, p),
                               n, 2 * n + 2)
        np.testing.assert_allclose(block, np.diag(part), atol=1e-9)


def test_circuits_with_complex_amplitudes():
    def prepare(wires):  # |psi> = cos(0.6)|0> + sin(0.6) e^{0.9 i}|1>
        qml.RY(1.2, wires[0])
        qml.PhaseShift(0.9, wires[0])

    psi = np.array([np.cos(0.6), np.sin(0.6) * np.exp(0.9j)])
    data, copy, flag, mix = registers(1)
    for p, part in ((0, psi.real), (1, psi.imag)):
        block = top_left_block(lambda: encode_report(prepare, data, copy, flag, mix, p), 1, 4)
        np.testing.assert_allclose(block, np.diag(part), atol=1e-9)
    block = top_left_block(lambda: encode_direct(prepare, data, copy), 1, 2)
    np.testing.assert_allclose(block, np.diag(psi), atol=1e-9)


def test_short_circuit_encodes_the_same_matrix():
    psi = random_state(3, seed=1)
    data, copy, *_ = registers(3)
    block = top_left_block(lambda: encode_direct(prepare_state(psi), data, copy), 3, 6)
    np.testing.assert_allclose(block, np.diag(psi), atol=1e-9)


@pytest.mark.parametrize("f, degree, parity", [(np.tanh, 11, 1), (np.cos, 12, 0)])
def test_angles_reproduce_the_polynomial(f, degree, parity):
    c = chebyshev_fit(lambda x: f(x) / 4, degree, parity)
    x = np.linspace(-1, 1, 41)
    np.testing.assert_allclose(sequence_value(qsp_angles(c), x).imag, chebyshev.chebval(x, c), atol=1e-10)


def test_angles_need_a_definite_parity():
    with pytest.raises(ValueError):
        qsp_angles([0.1, 0.1, 0.1])


@pytest.mark.parametrize("f, degree", [(np.tanh, 14), (np.sin, 10), (lambda x: -np.tanh(3 * x), 30)])
def test_whole_circuit_applies_the_function(f, degree):
    psi = random_state(3, seed=5)
    out, probability = apply_function(psi, f, degree)
    np.testing.assert_allclose(out, exact_output(psi, f), atol=1e-6)
    assert probability == pytest.approx(success_importance(psi, f), rel=1e-5)


@pytest.mark.parametrize("f, degree, parity, largest", [(np.tanh, 11, 1, np.tanh(1)), (np.cos, 10, 0, 1)])
def test_earlier_method_starts_from_the_uniform_state(f, degree, parity, largest):
    psi = random_state(3, seed=5)
    data, copy, flag, mix = registers(3)
    angles = circuit_angles(qsp_angles(chebyshev_fit(f, degree, parity) / (4 * largest)))

    def uniform(wires):
        for w in wires:
            qml.Hadamard(w)

    @qml.qnode(qml.device("default.qubit", wires=8))
    def circuit():
        transform_amplitudes(prepare_state(psi), angles, data, copy, flag, mix, start=uniform)
        return qml.state()

    state = circuit().reshape(8, -1)[:, 0]
    probability = np.linalg.norm(state) ** 2
    assert probability == pytest.approx(success_uniform(psi, f), rel=1e-5)
    np.testing.assert_allclose(state / np.sqrt(probability), exact_output(psi, f), atol=1e-6)


def test_uses_of_the_state_preparation():
    uses = []

    def prepare(wires):
        uses.append(wires)
        qml.RY(1.2, wires[0])

    data, copy, flag, mix = registers(1)
    angles = np.zeros(11)  # degree 10 in h(x), 11 in P(x) = x h(x)
    for circuit, expected in ((lambda: encode_report(prepare, data, copy, flag, mix), 6),
                              (lambda: encode_direct(prepare, data, copy), 1),
                              (lambda: transform_amplitudes(prepare, angles, data, copy, flag, mix), 11)):
        uses.clear()
        qml.tape.make_qscript(circuit)()
        assert len(uses) == expected


def test_importance_sampling_removes_the_dependence_on_n():
    small, large = random_state(4, seed=0), random_state(14, seed=0)
    assert success_importance(large, np.tanh) > 0.9 * success_importance(small, np.tanh)
    assert success_uniform(large, np.tanh) < success_uniform(small, np.tanh) / 500
    assert queries(10, success_uniform(large, np.tanh)) > 20 * queries(10, success_importance(large, np.tanh))


def test_tanh_series_is_inside_the_bound():
    x = np.linspace(-1, 1, 1001)
    for k in range(1, 26):
        assert np.abs(np.tanh(x) - tanh_taylor(x, k)).max() <= 9 * (2 / np.pi) ** k


def test_degree_grows_with_the_logarithm_of_the_error():
    degrees = [degree_needed(np.tanh, 10.0**-k) for k in (3, 6, 9)]
    assert degrees[1] - degrees[0] == pytest.approx(degrees[2] - degrees[1], abs=1)
