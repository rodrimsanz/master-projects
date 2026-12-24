"""Graph problems of the report, solved by counting photons."""

import itertools

import networkx as nx
import numpy as np

from .interferometer import success_probability
from .permanent import permanent, permanental_polynomial


def adjacency(graph):
    return nx.to_numpy_array(graph, nodelist=sorted(graph))


def report_graph():
    """The five-vertex graph of the report: a path that ends in the triangle 2-3-4."""
    return nx.Graph([(0, 1), (1, 3), (2, 3), (2, 4), (3, 4)])


# -------------------------------------------------------------------- densest subgraph


def subgraph_probabilities(graph, k, fixed=(), stacked=True):
    """Probability of the photon pattern of every k-vertex subgraph that contains `fixed`.

    stacked=True puts all of them in one interferometer (Eq. 46). stacked=False uses one
    small interferometer per subgraph, all with the same scale.
    """
    a = adjacency(graph)
    free = [v for v in range(len(a)) if v not in fixed]
    subsets = [tuple(sorted((*fixed, *s))) for s in itertools.combinations(free, k - len(fixed))]
    blocks = [a[np.ix_(s, s)] for s in subsets]
    sigma = np.linalg.norm(np.vstack(blocks), 2) if stacked else max(np.linalg.norm(b, 2) for b in blocks)
    return {s: float((permanent(b) / sigma**k) ** 2) for s, b in zip(subsets, blocks)}


def sample_subgraphs(graph, k, runs, fixed=(), stacked=True, seed=None):
    """Times that each pattern appears. Separate interferometers share the runs equally."""
    p = subgraph_probabilities(graph, k, fixed, stacked)
    values, rng = list(p.values()), np.random.default_rng(seed)
    if stacked:
        counts = rng.multinomial(runs, [*values, 1 - sum(values)])[:-1]
    else:
        counts = rng.binomial(runs // len(values), values)
    return dict(zip(p, counts.tolist()))


def edges_inside(graph, vertices):
    return graph.subgraph(vertices).number_of_edges()


# ------------------------------------------------------------------- graph isomorphism


def laplacian_polynomial(graph):
    """Permanental polynomial of the Laplacian: equal for isomorphic graphs."""
    return permanental_polynomial(nx.laplacian_matrix(graph, sorted(graph)).toarray().astype(float))


def may_be_isomorphic(g1, g2):
    """False proves that the graphs differ. True proves nothing."""
    return len(g1) == len(g2) and np.allclose(laplacian_polynomial(g1), laplacian_polynomial(g2))


# ---------------------------------------------------------------- probability boosting


def boosting_matrix():
    """Matrix of Eq. 61: K9 plus a vertex joined to vertices 2 and 3."""
    a = np.zeros((10, 10))
    a[:9, :9] = 1 - np.eye(9)
    a[9, 1:3] = a[1:3, 9] = 1
    return a


def boosting_ratio(matrix, w, row=-1):
    """Gain in success probability when one row is multiplied by w."""
    boosted = np.array(matrix, dtype=float)
    boosted[row] *= w
    return success_probability(boosted) / success_probability(matrix)
