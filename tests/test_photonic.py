import networkx as nx
import numpy as np
import pytest

from photonic_graphs.graphs import (adjacency, boosting_matrix, boosting_ratio, hint_quality, laplacian,
                                    laplacian_polynomial, may_be_isomorphic, report_graph, sample_subgraphs,
                                    subgraph_probabilities)
from photonic_graphs.interferometer import (dilation, estimate_permanent, output_distribution,
                                            output_probability, partly_distinguishable_probability,
                                            perceval_distribution, success_probability)
from photonic_graphs.permanent import (perfect_matchings, permanent, permanental_polynomial,
                                       permanent_by_definition)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_permanent_against_its_definition(n):
    rng = np.random.default_rng(n)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    assert permanent(a) == pytest.approx(permanent_by_definition(a))


def test_dilation_is_unitary_and_contains_the_graph():
    a = adjacency(nx.petersen_graph())
    u, sigma = dilation(a)
    np.testing.assert_allclose(u @ u.T, np.eye(20), atol=1e-12)
    np.testing.assert_allclose(u[:10, :10] * sigma, a, atol=1e-12)


def test_output_probability_gives_the_permanent():
    a = adjacency(nx.complete_graph(4))
    u, sigma = dilation(a)
    photons = (1, 1, 1, 1, 0, 0, 0, 0)
    assert output_probability(u, photons, photons) == pytest.approx((9 / sigma**4) ** 2)
    assert sum(output_distribution(u, photons).values()) == pytest.approx(1)


def test_distribution_agrees_with_perceval():
    u, _ = dilation(np.random.default_rng(3).normal(size=(3, 3)))
    photons = (1, 1, 1, 0, 0, 0)
    ours, theirs = output_distribution(u, photons), perceval_distribution(u, photons)
    for pattern, p in ours.items():
        assert theirs.get(pattern, 0) == pytest.approx(p, abs=1e-9)


def test_stacked_subgraphs_agree_with_the_full_interferometer():
    graph = nx.path_graph(3)
    pairs = subgraph_probabilities(graph, 2)
    a = adjacency(graph)
    stack = np.zeros((6, 6))
    stack[:, :2] = np.vstack([a[np.ix_(s, s)] for s in pairs])
    u, _ = dilation(stack)
    photons = (1, 1) + (0,) * 10
    for i, p in enumerate(pairs.values()):
        pattern = tuple(int(2 * i <= m < 2 * i + 2) for m in range(12))
        assert output_probability(u, photons, pattern) == pytest.approx(p)


@pytest.mark.parametrize("graph", [nx.cycle_graph(6), nx.complete_bipartite_graph(3, 3),
                                   nx.hypercube_graph(3)])
def test_matchings_of_a_bipartite_graph(graph):
    graph = nx.convert_node_labels_to_integers(graph)
    assert np.sqrt(permanent(adjacency(graph))) == pytest.approx(perfect_matchings(graph))


def test_permanental_polynomial():
    a = adjacency(nx.complete_graph(3))  # Per(x - A) = x^3 + 3x - 2
    np.testing.assert_allclose(permanental_polynomial(a), [-2, 3, 0, 1], atol=1e-10)


def test_densest_subgraph_of_the_report():
    counts = sample_subgraphs(report_graph(), 3, 100_000, seed=0)
    assert max(counts, key=counts.get) == (2, 3, 4)
    seeded = subgraph_probabilities(report_graph(), 3, fixed=(3,))
    assert len(seeded) == 6 and max(seeded, key=seeded.get) == (2, 3, 4)


def test_adding_an_edge_never_lowers_the_permanent():
    rng = np.random.default_rng(0)
    graph, values = nx.empty_graph(6), []
    for i in rng.permutation(15):
        graph.add_edge(*list(nx.complete_graph(6).edges)[i])
        values.append(permanent(adjacency(graph)))
    assert np.all(np.diff(values) >= -1e-9)


def test_but_more_edges_do_not_mean_a_larger_permanent():
    star, pairs = nx.star_graph(3), nx.Graph([(0, 1), (2, 3)])  # 3 edges and 2 edges
    assert (permanent(adjacency(star)), permanent(adjacency(pairs))) == (0, 1)
    k33 = nx.complete_bipartite_graph(3, 3)
    k5 = nx.disjoint_union(nx.complete_graph(5), nx.empty_graph(1))
    assert k5.number_of_edges() > k33.number_of_edges()
    assert permanent(adjacency(k5)) < permanent(adjacency(k33))


def test_how_often_the_permanent_finds_the_densest_subgraph():
    seven = [g for g in nx.graph_atlas_g() if len(g) == 7]
    assert hint_quality(seven, 4) == (1036, 1028, 647)


def test_laplacian_polynomial_is_an_invariant():
    graph = nx.gnp_random_graph(7, 0.5, seed=1)
    order = np.random.default_rng(0).permutation(7).tolist()
    assert may_be_isomorphic(graph, nx.relabel_nodes(graph, dict(enumerate(order))))
    assert not may_be_isomorphic(nx.cycle_graph(6), nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)))


def test_sign_of_the_laplacian_polynomial_is_known_for_negative_x():
    for g in (g for g in nx.graph_atlas_g() if len(g) == 5):
        for x in (0, -1, -3):  # Per(x I - L) = (-1)^n Per(|x| I + L), and |x| I + L is positive semidefinite
            assert -permanent(x * np.eye(5) - laplacian(g)) >= 0


def test_one_experiment_separates_the_hexagon_from_two_triangles():
    hexagon, triangles = nx.cycle_graph(6), nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    a, b = (laplacian(g) for g in (hexagon, triangles))
    assert (permanent(a), permanent(b)) == (200, 144)
    assert estimate_permanent(a, 100_000, seed=0) > 180 > estimate_permanent(b, 100_000, seed=0)


def test_laplacian_polynomial_does_not_prove_isomorphism():
    seven = [g for g in nx.graph_atlas_g() if len(g) == 7]
    seen, pairs = {}, []
    for g in seven:
        key = laplacian_polynomial(g)
        if key in seen:
            pairs.append((seen[key], g))
        seen[key] = g
    assert len(pairs) == 2
    assert not any(nx.is_isomorphic(a, b) for a, b in pairs)


def test_boosting_of_the_report():
    w = np.linspace(1, 6, 501)
    ratio = [boosting_ratio(boosting_matrix(), x) for x in w]
    assert w[np.argmax(ratio)] == pytest.approx(3.14, abs=0.01)
    assert max(ratio) == pytest.approx(4.62, abs=0.01)
    a = boosting_matrix()  # the condition of Lemma 5.0.1 is necessary and sufficient
    for x, gain in zip(w[1:], ratio[1:]):
        boosted = a * np.where(np.arange(10) == 9, x, 1)[:, None]
        assert (gain > 1) == (np.linalg.norm(a, 2) / np.linalg.norm(boosted, 2) > x ** (-1 / 10))


def test_section_6_of_the_report_works_only_for_a_single_edge():
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(500, 12, 12)))[0][:, :4, :4]
    assert np.linalg.norm(q, 2, axis=(1, 2)).max() <= 1 + 1e-12  # blocks of unitaries
    valid = []
    for g in nx.graph_atlas_g()[1:]:  # Eq. 63 needs (A + I) / 2 to be the projector on one state
        p = (adjacency(g) + np.eye(len(g))) / 2
        if np.allclose(p @ p, p) and np.isclose(np.trace(p), 1):
            valid.append(list(g.edges))
    assert valid == [[(0, 1)]]


def test_estimate_of_the_permanent():
    assert estimate_permanent(1 - np.eye(4), 10**7, seed=0) == pytest.approx(9, rel=0.02)


@pytest.mark.parametrize("indistinguishability", [0, 0.5, 1])
def test_distinguishable_photons_agree_with_perceval(indistinguishability):
    a = adjacency(nx.complete_graph(4))
    ours = partly_distinguishable_probability(a, indistinguishability)
    photons = (1, 1, 1, 1, 0, 0, 0, 0)
    theirs = perceval_distribution(dilation(a)[0], photons, indistinguishability)[photons]
    assert ours == pytest.approx(theirs, abs=1e-5)
    if indistinguishability in (0, 1):  # Per(A) for classical particles, Per(A)^2 for identical photons
        assert ours == pytest.approx(9 ** (1 + indistinguishability) / 3**8)


def test_runs_for_a_complete_graph():
    for n in (12, 20):
        runs = np.exp(2 * n) / (2 * np.pi * n)
        assert 1 / success_probability(1 - np.eye(n)) == pytest.approx(runs, rel=0.1)
