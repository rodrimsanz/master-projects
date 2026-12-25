"""Single photons in a linear interferometer whose matrix contains a graph.

With one photon in each of the first n modes, the probability of finding one photon in
each of the first n outputs is |Per(A)|^2 / sigma^(2n), where A / sigma is the top-left
block of the interferometer.
"""

import itertools
import math

import numpy as np

from .permanent import permanent


def dilation(matrix):
    """Unitary of 2n modes with A / sigma in its top-left block. Returns it and sigma."""
    u, s, vt = np.linalg.svd(np.asarray(matrix, dtype=float))
    sigma = s[0]
    s = s / sigma
    loss = np.sqrt(np.clip(1 - s**2, 0, None))
    a = u * s @ vt
    return np.block([[a, u * loss @ u.T], [vt.T * loss @ vt, -a.T]]), sigma


def output_probability(unitary, photons_in, photons_out):
    """Probability of an output pattern. Patterns list the number of photons per mode."""
    rows = np.repeat(np.arange(len(unitary)), photons_out)
    columns = np.repeat(np.arange(len(unitary)), photons_in)
    if len(rows) != len(columns):
        return 0.0
    repeated = math.prod(math.factorial(k) for k in (*photons_in, *photons_out))
    return abs(permanent(unitary[np.ix_(rows, columns)])) ** 2 / repeated


def output_distribution(unitary, photons_in):
    """Probability of every output pattern. There are C(m + n - 1, n) of them."""
    m, n = len(unitary), sum(photons_in)
    distribution = {}
    for modes in itertools.combinations_with_replacement(range(m), n):
        pattern = tuple(np.bincount(modes, minlength=m))
        distribution[pattern] = output_probability(unitary, photons_in, pattern)
    return distribution


def success_probability(matrix):
    """Probability of the pattern that carries |Per(A)|."""
    return abs(permanent(matrix)) ** 2 / np.linalg.norm(matrix, 2) ** (2 * len(matrix))


def estimate_permanent(matrix, runs, seed=None):
    """|Per(A)| as an experiment would find it: count how often the pattern appears."""
    hits = np.random.default_rng(seed).binomial(runs, success_probability(matrix))
    return np.linalg.norm(matrix, 2) ** len(matrix) * np.sqrt(hits / runs)


def partly_distinguishable_probability(matrix, indistinguishability):
    """Same pattern when every pair of photons has this indistinguishability (HOM visibility).

    1 means identical photons, |Per(A)|^2; 0 means classical particles, Per(|A|^2). It is
    Eq. 22 of Tichy, arXiv:1410.7687, a sum over all permutations, so keep n below 8.
    """
    a = np.asarray(matrix, dtype=float) / np.linalg.norm(matrix, 2)
    n = len(a)
    overlap, total = np.sqrt(indistinguishability), 0.0  # overlap of two wave functions
    for order in itertools.permutations(range(n)):
        moved = sum(i != j for i, j in enumerate(order))
        total += overlap**moved * permanent(a * a[:, list(order)])
    return total


def perceval_distribution(unitary, photons_in, indistinguishability=1):
    """The same distribution from Perceval, Quandela's simulator, as a cross-check."""
    import perceval as pcvl

    circuit = pcvl.Unitary(pcvl.Matrix(np.asarray(unitary, dtype=complex)))
    processor = pcvl.Processor("SLOS", circuit, pcvl.NoiseModel(indistinguishability=indistinguishability))
    processor.min_detected_photons_filter(0)
    processor.with_input(pcvl.BasicState([int(k) for k in photons_in]))
    results = pcvl.algorithm.Sampler(processor).probs()["results"]
    return {tuple(state): float(p) for state, p in results.items()}
