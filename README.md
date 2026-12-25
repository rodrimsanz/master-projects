# Master's projects

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Two reports written in January 2024 with Eliott Rambeau, during the MSc in Quantum Information at Sorbonne University (Paris). Each one explains and discusses a research paper. This repository puts code next to them. The main results of the reports are run and checked, and the statements that turned out wrong are corrected in the README of each folder.

| | Project | What the code shows |
|---|---|---|
| <img src="nonlinear_amplitudes/figures/circuit_output.png" width="330"> | **[Non-linear functions of quantum amplitudes](nonlinear_amplitudes)** <br> Report on Rattew and Rebentrost, [arXiv:2309.09839](https://arxiv.org/abs/2309.09839) | A complete circuit that applies tanh to the amplitudes of a state, and why the number of uses of the state preparation does not grow with the number of amplitudes |
| <img src="photonic_graphs/figures/densest_subgraph.png" width="330"> | **[Graph problems with single photons](photonic_graphs)** <br> Report on Mezher, Carvalho and Mansfield, [arXiv:2301.09594](https://arxiv.org/abs/2301.09594) | Matchings, dense subgraphs and isomorphism from photon counts, checked against Perceval, and the number of runs that they need |

## Run it

```bash
pip install -r requirements.txt
jupyter lab                                    # open notebook.ipynb in either folder

python -m nonlinear_amplitudes.make_figures    # redraw the figures
python -m photonic_graphs.make_figures

pip install -r requirements-dev.txt
pytest
```

Each folder holds the original report (`report.pdf`), the code, one notebook and the figures. The circuits run in [PennyLane](https://pennylane.ai) and the photonic simulations are compared with [Perceval](https://perceval.quandela.net).

## Authors

Reports: Eliott Rambeau and Rodrigo Martínez Sanz. Code in this repository: Rodrigo Martínez Sanz.
