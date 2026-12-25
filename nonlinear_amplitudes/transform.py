"""Non-linear transformations of amplitudes: run the circuit, and count its cost."""

import numpy as np
import pennylane as qml
from numpy.polynomial import chebyshev

from .circuits import prepare_state, registers, transform_amplitudes
from .qsp import chebyshev_fit, circuit_angles, qsp_angles

# Functions of Table 1 of the report
FUNCTIONS = {
    "tanh(x)": np.tanh,
    "sin(x)": np.sin,
    "exp(x)": np.exp,
    "cos(x)": np.cos,
    "1/(1+exp(-2x))": lambda x: 1 / (1 + np.exp(-2 * x)),
    "Gaussian": lambda x: np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
}


def over_x(f):
    """The function f(x)/x, for an odd f."""
    def h(x):
        x = np.where(np.abs(x) < 1e-6, 1e-6, x)
        return f(x) / x
    return h


def eta(f):
    """max |f(x)/x| on [-1, 1], the constant that sets the success probability."""
    x = np.linspace(1e-6, 1, 20001)
    return float(np.max(np.abs(f(x) / x)))


def apply_function(psi, f, degree):
    """Simulate the full circuit for an odd function f. `degree` is that of f(x)/x, even.

    Returns the normalised output state and the probability of success.
    """
    psi = np.asarray(psi, dtype=float)
    n = int(np.log2(len(psi)))
    h = chebyshev_fit(over_x(f), degree, parity=0) / (4 * eta(f))
    angles = circuit_angles(qsp_angles(h))
    data, copy, flag, mix = registers(n)

    @qml.qnode(qml.device("default.qubit", wires=2 * n + 2))
    def circuit():
        transform_amplitudes(prepare_state(psi), angles, data, copy, flag, mix)
        return qml.state()

    state = np.asarray(circuit()).reshape(2**n, -1)[:, 0]  # copy, flag and mix found in 0
    probability = float(np.sum(np.abs(state) ** 2))
    return np.real(state) / np.sqrt(probability), probability


def exact_output(psi, f):
    out = f(np.asarray(psi))
    return out / np.linalg.norm(out)


# -------------------------------------------------------------------------------- cost


def success_uniform(psi, f):
    """Previous method: apply f(A)/(4 max|f|) to the uniform superposition."""
    x = np.linspace(-1, 1, 20001)
    return float(np.mean(np.abs(f(psi)) ** 2) / (4 * np.abs(f(x)).max()) ** 2)


def success_importance(psi, f):
    """Importance sampling: apply f(A)/(4 eta A) to |psi> itself."""
    return float(np.sum(np.abs(f(psi)) ** 2) / (4 * eta(f)) ** 2)


def queries(degree, probability):
    """Uses of the state preparation U with amplitude amplification, for a known probability.

    With a polynomial P of this degree, each run of the circuit has `degree` uses of U in both
    methods: `degree` in P(A), or degree - 1 in h(A) plus one for |psi>.
    """
    rounds = np.ceil(np.pi / (4 * np.arcsin(np.sqrt(probability))) - 0.5)
    return int(degree * (2 * max(rounds, 0) + 1))


def random_state(n, seed=None):
    psi = np.random.default_rng(seed).normal(size=2**n)
    return psi / np.linalg.norm(psi)


# ----------------------------------------------------------------------- approximation


def tanh_taylor(x, terms):
    """Taylor polynomial of tanh with the given number of terms (Eq. 47)."""
    x = np.asarray(x, dtype=float)
    return sum(c * x ** (2 * k + 1) for k, c in enumerate(_tanh_coefficients(terms)))


def _tanh_coefficients(terms):
    """From y' = 1 - y^2, which avoids Bernoulli numbers."""
    c = [1.0]
    for k in range(1, terms):
        c.append(-sum(c[i] * c[k - 1 - i] for i in range(k)) / (2 * k + 1))
    return c


def degree_needed(f, error, max_degree=200):
    """Smallest Chebyshev degree that approximates f on [-1, 1] within `error`."""
    x = np.linspace(-1, 1, 2001)
    for degree in range(1, max_degree):
        if np.abs(chebyshev.chebval(x, chebyshev.chebinterpolate(f, degree)) - f(x)).max() <= error:
            return degree
    raise ValueError("max_degree is too small")
