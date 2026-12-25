"""Draw the figures of this project: python -m photonic_graphs.make_figures"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from style import CORAL, GREY, INK, MINT, MUSTARD, ROSE, SKY, SLATE, TEAL, dots, use_style

from .graphs import (adjacency, boosting_matrix, boosting_ratio, edges_inside, report_graph,
                     sample_subgraphs)
from .interferometer import (dilation, estimate_permanent, output_distribution,
                             partly_distinguishable_probability, success_probability)
from .permanent import permanent

FOLDER = Path(__file__).parent / "figures"


def draw_graph(ax, graph, positions, marked=(), title=""):
    for u, v in graph.edges:
        strong = u in marked and v in marked
        ax.plot(*zip(positions[u], positions[v]), color=CORAL if strong else INK,
                lw=3.5 if strong else 1.6, zorder=1)
    for v, (x, y) in positions.items():
        ax.plot(x, y, zorder=2, **dots(CORAL if v in marked else SKY, ms=21))
        ax.text(x, y, v, ha="center", va="center", fontsize=11, zorder=3)
    ax.margins(0.2)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")


def encoding():
    """A graph, the interferometer that contains it, and what the detectors see."""
    graph = nx.cycle_graph(4)
    unitary, _ = dilation(adjacency(graph))
    photons = (1, 1, 1, 1, 0, 0, 0, 0)
    distribution = output_distribution(unitary, photons)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), width_ratios=(0.8, 1, 1.35))
    draw_graph(axes[0], graph, {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (0, 0)}, title="Graph")
    colors = LinearSegmentedColormap.from_list("house", ["#ffffff", MUSTARD, CORAL])
    axes[1].imshow(np.abs(unitary), cmap=colors, vmin=0, vmax=1)
    axes[1].add_patch(plt.Rectangle((-0.5, -0.5), 4, 4, fill=False, ec=INK, lw=2.5))
    axes[1].set(title="Interferometer |U|, with A / σ in the box", xlabel="input mode", ylabel="output mode")
    axes[1].spines[["top", "right"]].set_visible(True)
    top = sorted(distribution, key=lambda t: (-round(distribution[t], 9), t))[:10]  # ties in a fixed order
    axes[2].barh(range(len(top)), [distribution[t] for t in top], edgecolor=INK, height=0.72,
                 color=[CORAL if t == photons else SKY for t in top])
    axes[2].set_yticks(range(len(top)), ["".join(map(str, t)) for t in top], family="monospace")
    axes[2].invert_yaxis()
    axes[2].set(title="Most likely photon patterns", xlabel="probability")
    axes[2].text(distribution[photons] + 0.002, top.index(photons), r"$|\mathrm{Per}\,A|^2/\sigma^{8}$",
                 va="center", color=CORAL)
    axes[2].set_xlim(0, distribution[top[0]] * 1.45)
    return fig


def densest_subgraph(runs=200_000):
    """The example of the report, and permanents of all graphs with six vertices."""
    graph = report_graph()
    counts = sample_subgraphs(graph, 3, runs, seed=1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), width_ratios=(0.9, 1, 1.3))
    positions = {0: (2.3, 2.0), 1: (1.7, 1.3), 3: (1, 0.6), 2: (0.6, -0.3), 4: (0, 0.35)}
    draw_graph(axes[0], graph, positions, marked=(2, 3, 4), title="Graph of the report")
    names = ["-".join(map(str, s)) for s in counts]
    best = max(counts, key=counts.get)
    axes[1].bar(names, counts.values(), edgecolor=INK, color=[CORAL if s == best else SKY for s in counts])
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].set(title=f"Photon patterns, {runs // 1000}k runs", ylabel="times seen")
    six = [g for g in nx.graph_atlas_g() if len(g) == 6]
    edges = np.array([g.number_of_edges() for g in six])
    values = np.array([permanent(adjacency(g)) for g in six])
    axes[2].scatter(edges + np.random.default_rng(0).uniform(-0.18, 0.18, len(edges)), values,
                    s=34, color=SLATE, edgecolor=INK, linewidth=0.7, alpha=0.8)
    for g, name, xy in ((nx.complete_bipartite_graph(3, 3), r"$K_{3,3}$", (6.4, 90)),
                        (nx.disjoint_union(nx.complete_graph(5), nx.empty_graph(1)),
                         r"$K_5$ + 1 vertex", (11.3, 0.35))):
        point = (g.number_of_edges(), permanent(adjacency(g)))
        axes[2].annotate(name, point, xy, color=CORAL, va="center",
                         arrowprops=dict(arrowstyle="-", color=CORAL))
        axes[2].plot(*point, **dots(CORAL))
    axes[2].set_yscale("symlog", linthresh=1)
    axes[2].set_ylim(-0.4, 500)
    axes[2].set(title="All 156 graphs with 6 vertices", xlabel="edges", ylabel="permanent")
    return fig


def boosting():
    """Gain when one row is multiplied by w, and why an unscaled encoding cannot exist."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    a = boosting_matrix()
    w = np.linspace(1, 9, 321)
    ratio = np.array([boosting_ratio(a, x) for x in w])
    best = int(np.argmax(ratio))
    axes[0].plot(w, ratio, color=CORAL)
    axes[0].axhline(1, color=GREY, lw=1, ls="--")
    axes[0].plot(w[best], ratio[best], **dots(CORAL, ms=9))
    axes[0].annotate(f"{ratio[best]:.1f} times at w = {w[best]:.1f}", (w[best], ratio[best]),
                     (4.4, ratio[best]), va="center")
    axes[0].set(title="Probability boosting, example of the paper", xlabel="factor w on row 10",
                ylabel="probability / original")
    sizes = np.arange(2, 11)
    rng = np.random.default_rng(0)
    largest = []
    for n in sizes:
        gauss = rng.normal(size=(200, 4 * n, 4 * n))
        blocks = np.linalg.qr(gauss)[0][:, :n, :n]
        largest.append(np.linalg.norm(blocks, 2, axis=(1, 2)).max())
    axes[1].plot(sizes, sizes - 1, label=r"needed: complete graph $K_n$", **dots(SLATE))
    axes[1].plot(sizes, largest, label="largest found in random unitaries", **dots(CORAL))
    axes[1].axhline(1, color=GREY, lw=1, ls="--")
    axes[1].set(title="Largest singular value of a block", xlabel="vertices n", ylabel=r"$\sigma_{max}$")
    axes[1].legend(fontsize=9.5)
    return fig


def cost():
    """Runs of the experiment against operations of the classical formula."""
    sizes = np.arange(4, 21, 2)
    regular = [nx.random_regular_graph(3, n, seed=2) for n in sizes]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    axes[0].semilogy(sizes, [1 / success_probability(1 - np.eye(n)) for n in sizes],
                     label=r"photons, complete graph", **dots(CORAL))
    axes[0].semilogy(sizes, [1 / success_probability(adjacency(g)) for g in regular], ls="--",
                     label="photons, 3-regular graph", **dots(MUSTARD))
    axes[0].semilogy(sizes, sizes * 2.0 ** (sizes - 1), label=r"classical: $n\,2^{n-1}$ products",
                     **dots(SLATE))
    axes[0].set(title="Runs until one useful event, and classical cost", xlabel="vertices n",
                ylabel="runs, or products")
    axes[0].legend(fontsize=9.5)
    runs = np.logspace(2, 6, 9).astype(int)
    for n, color in ((4, TEAL), (6, CORAL), (8, SLATE)):
        a = 1 - np.eye(n)
        exact = permanent(a)
        error = [np.mean([abs(estimate_permanent(a, r, s) / exact - 1) for s in range(300)]) for r in runs]
        axes[1].loglog(runs, error, label=f"complete graph, n = {n}", **dots(color))
    axes[1].set(title="Error of the estimated permanent", xlabel="runs", ylabel="mean relative error")
    axes[1].legend(fontsize=9.5)
    return fig


def noise():
    """Permanent that an experiment would report with photons that are not identical."""
    visibility = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for name, graph, color in (("4-cycle", nx.cycle_graph(4), TEAL),
                               ("complete, n = 4", nx.complete_graph(4), MUSTARD),
                               ("complete, n = 6", nx.complete_graph(6), CORAL)):
        a = adjacency(graph)
        p = np.array([partly_distinguishable_probability(a, x) for x in visibility])
        ax.plot(visibility, np.sqrt(p / p[-1]), label=name, **dots(color))
    ax.set(title="Effect of distinguishable photons",
           xlabel="indistinguishability of each pair (HOM visibility)",
           ylabel="estimated / true permanent", ylim=(0, 1.05))
    ax.legend(fontsize=9.5)
    return fig


def main():
    use_style()
    FOLDER.mkdir(exist_ok=True)
    for draw in (encoding, densest_subgraph, boosting, cost, noise):
        fig = draw()
        fig.savefig(FOLDER / f"{draw.__name__}.png")
        plt.close(fig)
        print("saved", draw.__name__)


if __name__ == "__main__":
    main()
