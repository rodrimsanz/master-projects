# Graph problems with single photons

Send $n$ identical photons through an interferometer. The probability of an output pattern is the squared **permanent** of a block of its matrix. Put the adjacency matrix of a graph in that block and the photons measure a property of the graph.

![A graph, its interferometer and the photon patterns](figures/encoding.png)

[`report.pdf`](report.pdf) (Eliott Rambeau and Rodrigo Martínez Sanz, January 2024) reviews photonic quantum computing and the paper by Mezher, Carvalho and Mansfield, *Solving graph problems with single photons and linear optics* ([Phys. Rev. A 108, 032405](https://doi.org/10.1103/PhysRevA.108.032405), [arXiv:2301.09594](https://arxiv.org/abs/2301.09594)). The encoding and the applications are theirs. The code here is new and does not reuse the notebook of the report.

## The encoding

A graph with $n$ vertices goes into $2n$ modes. With $\sigma$ the largest singular value of $A$ and one photon in each of the first $n$ modes,

```math
U=\begin{pmatrix} A/\sigma & \cdot\\ \cdot & \cdot\end{pmatrix},\qquad
p(1,\dots,1,0,\dots,0)=\frac{|\mathrm{Per}(A)|^2}{\sigma^{2n}}
```

The distribution over all patterns is computed exactly and agrees with [Perceval](https://perceval.quandela.net), Quandela's simulator.

## Applications

| Problem | How | Result in the notebook |
|---|---|---|
| Perfect matchings | $\sqrt{\mathrm{Per}(A)}$ for bipartite graphs | Equal to direct counting for the 6-cycle, $K_{3,3}$ and the cube |
| Densest subgraph | The most frequent pattern | Finds 2-3-4 in the graph of the report, and a hidden group of 4 among 8 vertices |
| Graph isomorphism | $\mathrm{Per}(xI-L)$ from $n+1$ experiments | Tells a hexagon from two triangles |

![Densest subgraph and permanents of small graphs](figures/densest_subgraph.png)

## Probability boosting

Multiplying a row of $A$ by $w$ multiplies the permanent by $w$ and also raises $\sigma$. For the 10 × 10 matrix of the report the probability grows 4.6 times at $w=3.1$, close to the values read from its plot (4.5 at 3.2).

![Probability boosting, and singular values of blocks of unitaries](figures/boosting.png)

## What it costs

The useful pattern is rare. For complete graphs it appears about once in $e^{2n}$ runs, up to a polynomial factor, while the classical formula needs about $n\,2^{n-1}$ products. For these graphs the classical calculation wins at every size, which agrees with the conclusion of the report: this is a way to use photonic hardware, not a speed-up.

![Runs needed, and error of the estimate](figures/cost.png)

Real photons are not perfectly identical. The estimate drops as they become distinguishable, and faster for larger graphs:

<p align="center"><img src="figures/noise.png" width="520" alt="Estimated permanent against photon indistinguishability"></p>

## Corrections to the report

Running the code on every small graph showed three statements that need a correction.

1. **Section 6 does not work.** It proposes an encoding of $A$ with no limit on its singular values. That is impossible: a block of a unitary matrix never has a singular value above 1, and the adjacency matrix of a triangle already has one equal to 2. The scaling by $\sigma$ cannot be avoided (right panel of the boosting figure).
2. **More edges do not always mean a larger permanent** (Lemma 3.3.2). Adding an edge to a graph never lowers its permanent, but two different graphs can be ordered the other way round: $K_{3,3}$ has 9 edges and permanent 36, and $K_5$ plus an isolated vertex has 10 edges and permanent 0. The most frequent pattern is a good hint of the densest subgraph, not a proof. For subgraphs of 4 vertices the hint is right in 1028 of the 1036 graphs with 7 vertices that give any signal.
3. **The density is $|E|/|V|$**, not $|V|/|E|$ (Definition 3.3.1).

Two limits to keep in mind as well. Stacking all the subgraphs in one interferometer raises $\sigma$: in the 8-vertex example, from one useful event in 81 runs to one in 8 million. And equal Laplacian polynomials do not prove isomorphism: two pairs of different graphs with 7 vertices share theirs.

## Code

| File | Content |
|---|---|
| `permanent.py` | Permanents (Glynn's formula), permanental polynomials, matchings |
| `interferometer.py` | Encoding, output probabilities, sampling, distinguishable photons, Perceval |
| `graphs.py` | Densest subgraph, isomorphism, boosting |
| `notebook.ipynb` | The applications step by step |

## References

- R. Mezher, A. F. Carvalho and S. Mansfield, [Phys. Rev. A 108, 032405](https://doi.org/10.1103/PhysRevA.108.032405) (2023).
- S. Aaronson and A. Arkhipov, *The computational complexity of linear optics*, [arXiv:1011.3245](https://arxiv.org/abs/1011.3245) (2010).
- N. Heurtel et al., *Perceval: a software platform for discrete variable photonic quantum computing*, [Quantum 7, 931](https://doi.org/10.22331/q-2023-02-21-931) (2023).
- R. Merris, K. R. Rebman and W. Watkins, *Permanental polynomials of graphs*, Linear Algebra Appl. 38, 273 (1981).
