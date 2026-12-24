# Non-linear functions of quantum amplitudes

Quantum gates are linear. Can a circuit still turn $\sum_j \psi_j|j\rangle$ into $\sum_j f(\psi_j)|j\rangle$, up to normalisation, with a non-linear $f$? Yes, with ancilla qubits and a measurement. Here the full circuit is built and simulated.

![Output amplitudes of the circuit against the exact functions](figures/circuit_output.png)

*A random state of 5 qubits goes through the circuit. Each dot is one of its 32 amplitudes.*

[`report.pdf`](report.pdf) (Eliott Rambeau and Rodrigo Martínez Sanz, January 2024) explains the paper by Rattew and Rebentrost, *Non-linear transformations of quantum amplitudes: exponential improvement, generalization, and applications* ([arXiv:2309.09839](https://arxiv.org/abs/2309.09839)). The method and the theorems are theirs.

## How it works

**1. Put the amplitudes on a diagonal.** Prepare $|\psi\rangle$ on a second register and add the data register to it with CNOT gates. If the second register is found in 0, the data register has been multiplied by $A=\mathrm{diag}(\psi_0,\dots,\psi_{N-1})$.

<p align="center"><img src="figures/block_encoding.png" width="560" alt="Circuit of the block encoding for two qubits"></p>

**2. Apply a polynomial to the diagonal.** Repeating the block encoding with rotations in between applies a polynomial $h(A)$ (quantum singular value transformation).

**3. Apply it to the right state.** Earlier work applied $f(A)$ to the uniform superposition. The amplitudes $f(\psi_j)$ are then of size $1/\sqrt N$ and the ancillas are almost never found in 0. The paper applies $h(x)=f(x)/x$ to $|\psi\rangle$ itself, which gives the same state with a probability that does not depend on $N$:

```math
h(A)\,|\psi\rangle=\sum_j \frac{f(\psi_j)}{\psi_j}\,\psi_j\,|j\rangle=\sum_j f(\psi_j)\,|j\rangle
```

![Success probability and queries against the number of qubits](figures/success_probability.png)

## What is checked

| Statement of the report | Check | Result |
|---|---|---|
| Theorem 3.0.1: the circuit $U^{(p)}$ encodes $\mathrm{Re}\,\psi$ or $\mathrm{Im}\,\psi$ | Matrix of the circuit, real and complex states | Holds to machine precision, with $n+2$ ancillas |
| Theorem 3.0.3: the output is $f(\psi_j)$ | Full simulation up to 12 qubits | Distance $2\times10^{-5}$ for tanh(6x) with degree 40, $10^{-12}$ for sin(5x) with degree 20 |
| Theorem 4.1.1: $\sqrt N$ less work for tanh | Queries with amplitude amplification, random states | At 16 qubits, 13 497 uses of $U$ against 77 |
| Lemma 4.1.2: Taylor error below $9(2/\pi)^k$ | Error on $[-1,1]$ for up to 30 terms | Holds, and the bound is loose |
| Table 1: cost grows as $\log(1/\epsilon)$ | Chebyshev degree for each function | At most 23 for an error of $10^{-12}$ |

![Polynomial approximations](figures/approximation.png)

## Corrections and limits

- The report gives three different numbers of ancillas for Theorem 3.0.1 ($n+2$, $n+3$ and $2n+1$). The circuit needs $n+2$ for the real or the imaginary part, and $n+3$ for both together.
- The last line of the appendix should read $-2\,\mathrm{Re}((-i)^p\psi_k)$, as in the main text.
- The code uses a shorter block encoding (circuit above) that needs one call to $U$ and $n$ CNOT gates. The circuit of the report is also in `circuits.py`.
- Importance sampling removes the dependence on $N$ when $f(x)\approx x$ near zero, but not always. For $f(x)=x^3$ the success probability still falls as $1/N^2$ (yellow line), because the output itself has a vanishing norm.
- $U$ has to be available as a circuit, with its inverse and its controlled version. Preparing an arbitrary $|\psi\rangle$ takes a number of gates that grows with $N$, and that cost is not counted here.
- The whole-circuit simulation covers odd functions. States are real and noise is not included.

## Code

| File | Content |
|---|---|
| `circuits.py` | Block encodings and the full circuit, in PennyLane |
| `qsp.py` | Rotation angles for a given polynomial |
| `transform.py` | Simulation, success probability, queries and polynomial degrees |
| `notebook.ipynb` | The method step by step |

## References

- A. G. Rattew and P. Rebentrost, [arXiv:2309.09839](https://arxiv.org/abs/2309.09839) (2023).
- N. Guo, K. Mitarai and K. Fujii, *Nonlinear transformation of complex amplitudes via quantum singular value transformation*, [Phys. Rev. Research 6, 043227](https://doi.org/10.1103/PhysRevResearch.6.043227) (2024).
- A. Gilyén, Y. Su, G. H. Low and N. Wiebe, *Quantum singular value transformation and beyond*, [arXiv:1806.01838](https://arxiv.org/abs/1806.01838) (2018).
- Y. Dong, L. Lin, H. Ni and J. Wang, *Infinite quantum signal processing*, [arXiv:2209.10162](https://arxiv.org/abs/2209.10162) (2022).
