# ResearchGate upload

Upload the repository ZIP as a Data/Software item.

Suggested metadata:

- **Title:** QFMT Research Simulator: Reproducibility Code for the Fibonacci--Mellin Transform
- **Type:** Data / Software
- **Version:** 0.1.0
- **Date:** June 2026
- **Author:** Pasquale Camelia
- **License:** CC BY-NC 4.0
- **Related publication:** the current Fibonacci--Mellin Transform paper

Suggested description:

> Reproducibility software for the finite Fibonacci--Mellin transform. The package builds the canonical FMT matrix, certifies its SVD polar factor, evaluates conditioning and precision dependence, validates the coherent rank-one reduction, constructs a POVM and Halmos block dilation, and runs controlled Monte Carlo benchmarks against the DFT. Exploratory noncommuting-versus-commuting simulations are clearly separated from the reproducible mathematical core and do not constitute evidence of quantum advantage or a physical topological phase.

Before upload:

1. run `pytest`;
2. run the quick configuration;
3. retain the generated `outputs/quick` directory;
4. create the ZIP from the repository root;
5. connect the record to the FMT paper, not to Structural Constraints.
