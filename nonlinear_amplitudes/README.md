# Non-linear functions of quantum amplitudes

Quantum gates are linear. Can a circuit still turn $\sum_j \psi_j|j\rangle$ into $\sum_j f(\psi_j)|j\rangle$, up to normalisation, with a non-linear $f$? Yes, if it can use the circuit $U$ that prepares $|\psi\rangle$ several times. Each use brings one more factor $\psi_j$, and a measurement of ancilla qubits keeps the products that we want. Here the full circuit is built and simulated.

![Output amplitudes of the circuit against the exact functions](figures/circuit_output.png)

*A random state of 5 qubits goes through the circuit. Each dot is one of its 32 amplitudes.*

The method and the theorems are by **Arthur G. Rattew and Patrick Rebentrost**, *Non-linear transformations of quantum amplitudes: exponential improvement, generalization, and applications*, [arXiv:2309.09839](https://arxiv.org/abs/2309.09839) (2023). [`report.pdf`](report.pdf) (Eliott Rambeau and Rodrigo Martínez Sanz, January 2024) explains their paper and has the same title. The paper is theoretical. The code and the numbers below were made for this repository.

## How it works

**1. Put the amplitudes on a diagonal.** Prepare $|\psi\rangle$ on a second register and add the data register to it with CNOT gates. If the second register is found in 0, the data register has been multiplied by $A=\mathrm{diag}(\psi_0,\dots,\psi_{N-1})$. This is a block encoding of $A$.

<p align="center"><img src="figures/block_encoding.png" width="560" alt="Circuit of the block encoding for two qubits"></p>

This circuit uses $U$ once. It is the known circuit for the entry-by-entry product of two states ([Holmes et al.](https://arxiv.org/abs/2112.12307)). The report and the paper use a longer one with six controlled uses of $U$ or its inverse, which is also in `circuits.py`.

**2. Apply a polynomial to the diagonal.** Repeating the block encoding with rotations in between applies a polynomial $h(A)$ (quantum singular value transformation).

**3. Apply it to the right state.** Earlier work ([Guo, Mitarai and Fujii](https://arxiv.org/abs/2107.10764)) applied $f(A)$ to the uniform superposition. For a function like tanh, the values $f(\psi_j)$ are of size $1/\sqrt N$ and the ancillas are almost never found in 0. The paper applies $h(x)=f(x)/x$ to $|\psi\rangle$ itself. The output is the same state, and for tanh the probability does not fall with $N$:

```math
h(A)\,|\psi\rangle=\sum_j \frac{f(\psi_j)}{\psi_j}\,\psi_j\,|j\rangle=\sum_j f(\psi_j)\,|j\rangle
```

![Success probability and uses of U against the number of qubits](figures/success_probability.png)

*Random real states, average of 20. Right: both methods use the same polynomial of degree 11 and amplitude amplification.*

## What is checked

| Statement of the report | In the paper | Check | Result |
|---|---|---|---|
| Theorem 3.0.1: the circuit $U^{(p)}$ encodes $\mathrm{Re}(\psi)$ or $\mathrm{Im}(\psi)$ | Lemma 6 | Matrix of the circuit, real and complex states | Holds to machine precision, with $n+2$ ancillas |
| Theorem 3.0.3: the output is $f(\psi_j)$ | Theorem 3 | Full simulation, 5-qubit state and 7 ancillas | Distance $2\times10^{-5}$ for tanh(6x) with degree 40, $10^{-12}$ for sin(5x) with degree 20 |
| Theorem 4.1.1: $\sqrt N$ fewer uses of $U$ for tanh | Theorem 6 | Success probability formulas (compared with the circuit in the tests), random states | At 16 qubits, 13 497 uses of $U$ against 77 |
| Lemma 4.1.2: Taylor error below $9(2/\pi)^k$ | Lemma 14 | Error on $[-1,1]$ for up to 30 terms | Holds, and the bound is loose |
| Table 1: the degree grows as $\log(1/\epsilon)$ | Theorem 5 | Chebyshev degree for each function | At most 23 for an error of $10^{-12}$ |

![Polynomial approximations](figures/approximation.png)

## Corrections to the report

- Section 1 says that ignoring the ancillas makes the map non-linear. It does not. With one copy of $|\psi\rangle$, ancillas and a measurement give a linear map, up to normalisation. The non-linearity comes from using $U$ many times.
- Section 1 gives a cost of $N \mathrm{polylog}(N)$ for the earlier method. It is $\sqrt N \mathrm{polylog}(N)$, as in Theorem 4.1.1.
- Theorems 3.0.3 and 4.1.1 need real amplitudes. The paper says so, the report does not.
- Equation 13 counts $2n+1$ ancillas for $U^{(p)}$. There are $n+2$. The $n+3$ of Theorem 3.0.1 is for complex amplitudes, where the real and the imaginary part are joined.
- Section 3 says that the method only helps when the degree $k$ is large. The factor $\sqrt N$ is there for any fixed degree (figure above).
- The cost in the conclusion is the classical cost of the rotation angles. The number of uses of $U$ is $O(k\eta/\mathcal N)$, where $\mathcal N$ is the norm of the output.
- The last line of the appendix has an extra factor of 2. It should be $-2 \mathrm{Re}((-i)^p\psi_k)$, as in Equation 20.

## Limits

- Importance sampling needs $f(0)=0$. The functions of Table 1 with $f(0)\neq0$ (exp, cos, logistic, Gaussian) do not need it: the uniform state already works for them (teal line), and the paper uses it.
- The dependence on $N$ disappears when $f(x)\approx x$ near zero, but not always. For $f(x)=x^3$ and random states the success probability still falls as $1/N^2$ (yellow line), because the output itself has a vanishing norm.
- The degree 11 keeps the error of $\tanh(x)/x$ below $10^{-6}$, and then the error of the output is below $3\times10^{-6}$ for every $N$. The general bound of the paper is $O(\log(N/\epsilon))$ uses of $U$.
- The factor $1/4$ of the theorem is kept in both methods. It covers any polynomial. For real odd or even ones a factor close to 1 is enough, and the probabilities would be up to 16 times larger.
- $U$ has to be available as a circuit, with its inverse. Preparing an arbitrary $|\psi\rangle$ takes a number of gates that grows with $N$, and that cost is not counted here.
- The simulation of the whole circuit covers real states and odd functions, without noise.

## Code

| File | Content |
|---|---|
| `circuits.py` | Block encodings and the full circuit, in PennyLane |
| `qsp.py` | Rotation angles for a given polynomial |
| `transform.py` | Simulation, success probability, uses of $U$ and polynomial degrees |
| `notebook.ipynb` | The method step by step |

## References

- A. G. Rattew and P. Rebentrost, *Non-linear transformations of quantum amplitudes: exponential improvement, generalization, and applications*, [arXiv:2309.09839](https://arxiv.org/abs/2309.09839) (2023). The paper explained here.
- N. Guo, K. Mitarai and K. Fujii, *Nonlinear transformation of complex amplitudes via quantum singular value transformation*, [Phys. Rev. Research 6, 043227](https://doi.org/10.1103/PhysRevResearch.6.043227) (2024), [arXiv:2107.10764](https://arxiv.org/abs/2107.10764). The earlier method.
- Z. Holmes, N. J. Coble, A. T. Sornborger and Y. Subaşı, *Nonlinear transformations in quantum computation*, [Phys. Rev. Research 5, 013105](https://doi.org/10.1103/PhysRevResearch.5.013105) (2023), [arXiv:2112.12307](https://arxiv.org/abs/2112.12307). The short circuit of step 1.
- A. Gilyén, Y. Su, G. H. Low and N. Wiebe, *Quantum singular value transformation and beyond: exponential improvements for quantum matrix arithmetics*, [STOC 2019](https://doi.org/10.1145/3313276.3316366), [arXiv:1806.01838](https://arxiv.org/abs/1806.01838).
- Y. Dong, L. Lin, H. Ni and J. Wang, *Infinite quantum signal processing*, [Quantum 8, 1558](https://doi.org/10.22331/q-2024-12-10-1558) (2024), [arXiv:2209.10162](https://arxiv.org/abs/2209.10162). The iteration in `qsp.py`.
