"""Draw the figures of this project: python -m nonlinear_amplitudes.make_figures"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import CORAL, GREY, INK, MINT, MUSTARD, ROSE, SKY, SLATE, TEAL, dots, use_style

from .transform import (FUNCTIONS, apply_function, degree_needed, exact_output, over_x, queries,
                        random_state, success_importance, success_uniform, tanh_taylor)

FOLDER = Path(__file__).parent / "figures"


def block_encoding():
    """Circuit that puts the amplitudes of |psi> on a diagonal, for two qubits."""
    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    y = {"d0": 3, "d1": 2, "c0": 1, "c1": 0}
    for name, height in y.items():
        ax.plot([0.35, 6], [height, height], color=INK, lw=1.3, zorder=0)
    ax.text(0.25, 2.5, r"$|k\rangle$", ha="right", va="center", fontsize=14)
    ax.text(0.25, 0.5, r"$|00\rangle$", ha="right", va="center", fontsize=14)
    ax.add_patch(plt.Rectangle((0.9, -0.4), 1.2, 1.8, fc=CORAL, ec=INK, lw=1.4))
    ax.text(1.5, 0.5, "U", ha="center", va="center", fontsize=16)
    for x, control, target in ((3, "d0", "c0"), (4, "d1", "c1")):
        ax.plot([x, x], [y[target] - 0.2, y[control]], color=INK, lw=1.3)
        ax.plot(x, y[control], "o", color=INK, ms=8)
        ax.add_patch(plt.Circle((x, y[target]), 0.2, fc=MINT, ec=INK, lw=1.4))
        ax.plot([x - 0.2, x + 0.2], [y[target]] * 2, color=INK, lw=1.3)
        ax.plot([x, x], [y[target] - 0.2, y[target] + 0.2], color=INK, lw=1.3)
    for name in ("c0", "c1"):
        ax.add_patch(plt.Rectangle((4.9, y[name] - 0.3), 0.8, 0.6, fc=SKY, ec=INK, lw=1.4))
        ax.text(5.3, y[name], "0?", ha="center", va="center", fontsize=12)
    ax.text(6.15, 2.5, r"$\psi_k\,|k\rangle$", va="center", fontsize=16)
    ax.text(1.5, -0.62, r"prepares $|\psi\rangle$", ha="center", va="top", fontsize=11, color=GREY)
    ax.text(3.5, -0.62, "adds k (XOR)", ha="center", va="top", fontsize=11, color=GREY)
    ax.text(5.3, -0.62, "keep if 00", ha="center", va="top", fontsize=11, color=GREY)
    ax.set(xlim=(-0.4, 7.2), ylim=(-1.05, 3.4), aspect="equal")
    ax.axis("off")
    return fig


def circuit_output(n=5):
    """Amplitudes that come out of the full circuit against the amplitudes that go in."""
    psi = random_state(n, seed=4)
    cases = [("tanh(6x)", lambda x: np.tanh(6 * x), 40, CORAL),
             ("sin(5x)", lambda x: np.sin(5 * x), 20, TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    x = np.linspace(-0.6, 0.6, 300)
    for ax, (name, f, degree, color) in zip(axes, cases):
        out, probability = apply_function(psi, f, degree)
        norm = np.linalg.norm(f(psi))
        ax.plot(x, f(x), color=GREY, lw=1.6, label=f"{name}, exact")
        ax.plot(psi, out * norm, ls="", label="circuit", **dots(color))
        ax.axhline(0, color=INK, lw=0.6)
        ax.set(title=name, xlabel=r"input amplitude $\psi_j$", ylabel=r"output amplitude $\times$ norm")
        ax.legend(loc="upper left")
        error = np.linalg.norm(out - exact_output(psi, f))
        ax.text(0.97, 0.05, f"error {error:.0e}\nsuccess {probability:.1%}", transform=ax.transAxes,
                ha="right", fontsize=10, color=GREY)
    return fig


def success_probability(qubits=range(2, 19), samples=20):
    """Success probability and number of queries of both methods, for random states."""
    qubits = np.array(list(qubits))

    def average(method, f):
        return np.array([np.mean([method(random_state(n, s), f) for s in range(samples)]) for n in qubits])

    cube = lambda x: x**3  # noqa: E731
    old, new = average(success_uniform, np.tanh), average(success_importance, np.tanh)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    axes[0].semilogy(qubits, new, label="tanh, importance sampling", **dots(CORAL))
    axes[0].semilogy(qubits, average(success_uniform, np.exp), label="exp, uniform state", **dots(TEAL))
    axes[0].semilogy(qubits, old, label="tanh, uniform state", **dots(SLATE))
    axes[0].semilogy(qubits, average(success_importance, cube), ls="--",
                     label=r"$x^3$, importance sampling", **dots(MUSTARD))
    axes[0].set(title="Success probability", xlabel="qubits n", ylabel="probability")
    axes[0].legend(fontsize=9.5)
    degree = degree_needed(over_x(np.tanh), 1e-6) + 1  # of P(x) = x h(x)
    axes[1].semilogy(qubits, [queries(degree, p) for p in old], label="uniform state", **dots(SLATE))
    axes[1].semilogy(qubits, [queries(degree, p) for p in new], label="importance sampling", **dots(CORAL))
    reference = queries(degree, old[0]) * 2.0 ** ((qubits - qubits[0]) / 2)
    axes[1].semilogy(qubits, reference * 1.6, ":", color=GREY, label=r"growth of $\sqrt{N}$")
    axes[1].set(title="Cost of preparing tanh(ψ)", xlabel="qubits n", ylabel="uses of U")
    axes[1].legend(fontsize=9.5)
    return fig


def approximation():
    """Polynomial degree: the tanh lemma, and the functions of Table 1."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    x = np.linspace(-1, 1, 2001)
    terms = np.arange(1, 31)
    taylor = [np.abs(np.tanh(x) - tanh_taylor(x, k)).max() for k in terms]
    axes[0].semilogy(terms, 9 * (2 / np.pi) ** terms, "--", color=GREY, label=r"bound $9\,(2/\pi)^k$")
    axes[0].semilogy(terms, taylor, label="Taylor series", **dots(CORAL, ms=5))
    axes[0].set(title="tanh: Taylor error with k terms", xlabel="terms k", ylabel="largest error on [-1, 1]")
    axes[0].legend(fontsize=9.5)
    errors = 10.0 ** -np.arange(1, 13)
    for (name, f), color in zip(FUNCTIONS.items(), (CORAL, TEAL, SLATE, MUSTARD, INK, ROSE)):
        axes[1].plot(1 / errors, [degree_needed(f, e) for e in errors], label=name, **dots(color, ms=5))
    axes[1].set(xscale="log", title="Table 1: degree needed (Chebyshev)", xlabel=r"$1/\epsilon$",
                ylabel="polynomial degree")
    axes[1].legend(fontsize=9)
    return fig


def main():
    use_style()
    FOLDER.mkdir(exist_ok=True)
    for draw in (block_encoding, circuit_output, success_probability, approximation):
        fig = draw()
        fig.savefig(FOLDER / f"{draw.__name__}.png")
        plt.close(fig)
        print("saved", draw.__name__)


if __name__ == "__main__":
    main()
