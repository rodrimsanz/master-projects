# Graph problems with single photons

Send $n$ identical photons through an interferometer. The probability of finding one photon in each of $n$ chosen outputs is the squared **permanent** of a block of its matrix. Put the adjacency matrix of a graph in that block and the photons measure a property of the graph.

![A graph, its interferometer and the photon patterns](figures/encoding.png)

The encoding, the applications and the boosting method are by **Rawad Mezher, Ana Filipa Carvalho and Shane Mansfield**, *Solving graph problems with single photons and linear optics*, [Phys. Rev. A 108, 032405](https://doi.org/10.1103/PhysRevA.108.032405) (2023), [arXiv:2301.09594](https://arxiv.org/abs/2301.09594). [`report.pdf`](report.pdf) (Eliott Rambeau and Rodrigo Martínez Sanz, January 2024) introduces photonic quantum computing and reviews their paper. The code here is new. It uses neither [the code of the paper](https://github.com/Quandela/matrix-encoding-problems) nor the notebook of the report.

## The encoding

A graph with $n$ vertices goes into $2n$ modes. With $\sigma$ the largest singular value of $A$ and one photon in each of the first $n$ modes,

```math
U=\begin{pmatrix} A/\sigma & \cdot\\ \cdot & \cdot\end{pmatrix},\qquad
p(1,\dots,1,0,\dots,0)=\frac{|\mathrm{Per}(A)|^2}{\sigma^{2n}}
```

The other three blocks make $U$ unitary. The link between photons and permanents is the one of boson sampling ([Aaronson and Arkhipov](https://arxiv.org/abs/1011.3245)). The probabilities of all patterns are computed exactly and agree with [Perceval](https://perceval.quandela.net), Quandela's simulator. The photon counts below are drawn at random from these probabilities.

## Applications

| Problem | What the photons give | Result in the notebook |
|---|---|---|
| Perfect matchings | Their number, $\sqrt{\mathrm{Per}(A)}$, for bipartite graphs | Equal to direct counting for the 6-cycle, $K_{3,3}$ and the cube |
| Densest subgraph | The most frequent pattern points to it | Finds 2-3-4 in the graph of the report, and a hidden group of 4 among 8 vertices |
| Graph isomorphism | The size of $\mathrm{Per}(xI-L)$, with $L$ the Laplacian. If it differs at any $x$, the graphs are different | A hexagon and two triangles differ at $x=0$: 200 and 144 (208 and 144 from 100 000 runs) |

![Densest subgraph and permanents of small graphs](figures/densest_subgraph.png)

The use of photon counts to find dense subgraphs comes from [Arrazola and Bromley](https://arxiv.org/abs/1803.10730), who worked with squeezed light. The Laplacian polynomial was studied by [Merris, Rebman and Watkins](https://doi.org/10.1016/0024-3795%2881%2990026-4), and $n+1$ values of $x$ give all its coefficients. Photons do not see the sign of the permanent, so one takes $x\leq 0$. The sign is then $(-1)^n$, because $|x|I+L$ is positive semidefinite.

## Probability boosting

Multiplying a row of $A$ by $w$ multiplies the permanent by $w$ and also raises $\sigma$ to a new value $\sigma_w$. The probability changes by a factor $w^2(\sigma/\sigma_w)^{2n}$. For the 10 × 10 matrix of the paper it grows 4.6 times at $w=3.1$ (the paper and the report read 4.5 from a plot). The pattern is still rare: from 3 to 14 events in $10^9$ runs.

![Probability boosting, and singular values of blocks of unitaries](figures/boosting.png)

## What it costs

For complete graphs the useful pattern appears about once in $e^{2n}/(2\pi n)$ runs, while the classical formula gives the exact permanent with about $n2^{n-1}$ products. With 20 vertices this is $2\times10^{15}$ runs against $10^7$ products. The classical count is lower from 3 vertices on, and also for the 3-regular graphs of the figure.

![Runs needed, and error of the estimate](figures/cost.png)

An approximate answer does not change this. An adjacency matrix has no negative entries, and for such matrices a classical randomised algorithm finds the permanent with a small relative error in polynomial time ([Jerrum, Sinclair and Vigoda](https://doi.org/10.1145/1008731.1008738)). The paper itself says that the method gives no superpolynomial advantage, and leaves open a practical one for particular cases.

Real photons are not perfectly identical. For a matrix without negative entries this can only lower the estimate, and more for the larger graph:

<p align="center"><img src="figures/noise.png" width="520" alt="Estimated permanent against photon indistinguishability"></p>

With an indistinguishability of 0.9 the estimate falls by 7 % for the complete graph with 4 vertices and by 12 % with 6. The model gives the same indistinguishability to every pair of photons ([Tichy](https://arxiv.org/abs/1410.7687), Eq. 22) and agrees with Perceval. It has no photon loss and no multiphoton emission. The four estimates measured in the paper on a real device are also below the exact values (Table II), and the authors give distinguishable photons as one of the possible reasons.

## Corrections to the report

1. **Section 6 does not work.** It proposes an encoding of $A$ with no limit on its singular values. That is impossible: a block of a unitary matrix never has a singular value above 1, and the adjacency matrix of a triangle has one equal to 2 (right panel of the boosting figure). The error is in Eq. 63. Its left side is the projector on one state, with trace 1, and its right side is $(A+I)/2$, with trace $n/2$. They are equal only for two vertices joined by an edge.
2. **More edges do not always mean a larger permanent** (Lemma 3.3.2). The permanent counts the ways to cover all the vertices with separate edges and cycles, and each cycle counts twice. Two separate edges have permanent 1, and a star with 3 edges has permanent 0. The figure above marks a larger example: $K_{3,3}$ (9 edges, permanent 36) and $K_5$ plus an isolated vertex (10 edges, permanent 0). The proof only covers a graph that gains an edge, and there the permanent never goes down. The paper does not make this mistake: it proves an upper bound that grows with the number of edges, and says that this is not the same.
3. **The density** is $|E|/|V|$, not $|V|/|E|$ (Definition 3.3.1).
4. **The condition for boosting is also sufficient** (Lemma 5.0.1 says only necessary), if $\mathrm{Per}(A)\neq0$. Every step of the proof can be reversed.
5. **Two exponents.** The probability in Eq. 47 has $\sigma^{2k}$ in the denominator, with $k$ the number of photons, and Eq. 54 needs $\sigma^n$.

## Limits

- The most frequent pattern is a hint of the densest subgraph, not a proof. For subgraphs of 4 vertices, 1036 of the 1044 graphs with 7 vertices give a signal. In 1028 of them a densest subgraph has the largest permanent. In 381 of these, a subgraph with fewer edges has the same permanent, so the edges of the tied ones have to be counted, as the report says.
- One interferometer with all the subgraphs has a large $\sigma$. In the 8-vertex example it gives one useful event in 8 million runs. With a small interferometer for each of the 70 subgraphs, about 5700 runs in total are enough for one.
- To build these interferometers one has to write down every subgraph, and then counting its edges is easier than measuring its permanent. This is an example of the method, not a faster search.
- Equal Laplacian polynomials do not prove isomorphism, as the paper and the report say. Among the graphs with 7 vertices, two pairs of different graphs share theirs.

## Code

| File | Content |
|---|---|
| `permanent.py` | Permanents (Glynn's formula), permanental polynomials, matchings |
| `interferometer.py` | Encoding, output probabilities, sampling, distinguishable photons, Perceval |
| `graphs.py` | Densest subgraph, isomorphism, boosting |
| `make_figures.py` | Figures of this page |
| `notebook.ipynb` | The applications step by step |

## References

- R. Mezher, A. F. Carvalho and S. Mansfield, *Solving graph problems with single photons and linear optics*, [Phys. Rev. A 108, 032405](https://doi.org/10.1103/PhysRevA.108.032405) (2023).
- S. Aaronson and A. Arkhipov, *The computational complexity of linear optics*, [arXiv:1011.3245](https://arxiv.org/abs/1011.3245) (2010).
- J. M. Arrazola and T. R. Bromley, *Using Gaussian boson sampling to find dense subgraphs*, [Phys. Rev. Lett. 121, 030503](https://doi.org/10.1103/PhysRevLett.121.030503) (2018).
- N. Heurtel et al., *Perceval: a software platform for discrete variable photonic quantum computing*, [Quantum 7, 931](https://doi.org/10.22331/q-2023-02-21-931) (2023).
- M. Jerrum, A. Sinclair and E. Vigoda, *A polynomial-time approximation algorithm for the permanent of a matrix with nonnegative entries*, [J. ACM 51, 671](https://doi.org/10.1145/1008731.1008738) (2004).
- R. Merris, K. R. Rebman and W. Watkins, *Permanental polynomials of graphs*, [Linear Algebra Appl. 38, 273](https://doi.org/10.1016/0024-3795%2881%2990026-4) (1981).
- M. C. Tichy, *Sampling of partially distinguishable bosons and the relation to the multidimensional permanent*, [Phys. Rev. A 91, 022316](https://doi.org/10.1103/PhysRevA.91.022316) (2015).
