<p align="center">
  <img src="assets/branding/channels4_profile.jpg" alt="Pasquale Camelia scientific logo" width="144" />
</p>

# QFMT Research Simulator

[![tests](https://github.com/pasqualecamelia/qfmt-research-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/pasqualecamelia/qfmt-research-simulator/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey)](LICENSE)

Professional, reproducible numerical software for the finite Fibonacci--Mellin transform (FMT) and exploratory Quantum-FMT (QFMT) studies.

```bash
git clone https://github.com/pasqualecamelia/qfmt-research-simulator
cd qfmt-research-simulator
make dev          # editable install with the test extras
make test         # 25 tests
make gate         # build verifier: metadata, certification, shipped outputs
make certify      # multiprecision certification, 40-120 digits, JSON output
make quick        # full quick profile into outputs/quick
```

**One number to know before reading anything else:** the frame is
ill-conditioned, `kappa(F_phi) = 4.70161841441e18` (certified). Double
precision resolves neither the smallest singular values nor the polar factor
of the exact frame; see [Certified numerics](#certified-numerics-v030) below
and `tools/certify_precision.py`. The coisometry identities are unaffected --
they hold for any unitary.

## Scientific scope

The package separates three levels that must not be conflated:

1. **Reproducible FMT core**
   - canonical golden lattice and frequency set;
   - finite FMT matrix \(F_\varphi\);
   - Gram and singular-value diagnostics;
   - SVD polar factor \(U_\varphi\);
   - thresholded pseudoinverse and precision sweep;
   - coherent rank-one reduction \(p_\Omega, R_\chi\).

2. **Quantum numerical constructions**
   - \(10\times10\) polar unitary and \(16\times16\) four-qubit embedding;
   - canonical POVM from the polar tight frame;
   - Halmos block dilation of the non-unitary FMT matrix;
   - optional Qiskit circuit synthesis;
   - depolarizing and phase-jitter fidelity sweeps.

3. **Exploratory benchmarks**
   - Monte Carlo comparison with the unitary DFT;
   - harmonic, chirp, log-periodic and sparse golden signals;
   - synthetic noncommuting Fibonacci-braid proxy versus commuting control;
   - repeated out-of-fold classification, bootstrap confidence intervals and permutation tests.

The exploratory topological benchmark is a **methodological stress test**, not experimental evidence of a topological phase, quantum advantage, or physical implementation.

## Canonical transform

The implemented matrix is

\[
(F_\varphi)_{jk}=\frac{1}{\sqrt N}
\exp\!\left(i\,\omega_j\log x_k\right),
\qquad
x_k=\varphi^{k/r},\quad
\omega_j=\varphi^{(j-r)/r}.
\]

For the canonical configuration \(N=10\), \(r=5\). The matrix is strongly ill-conditioned. The package therefore avoids a naive inverse in the scientific workflow and provides:

- truncated SVD reconstruction;
- explicit threshold sweeps;
- arbitrary-precision singular spectra;
- polar unitarization through \(F=W\Sigma V^*\), \(U_\varphi=WV^*\).

## Repository layout

```text
qfmt_research_simulator/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── Makefile
├── configs/
│   ├── quick.yaml
│   └── canonical.yaml
├── src/qfmt/
│   ├── benchmarks.py
│   ├── cli.py
│   ├── coherent.py
│   ├── constants.py
│   ├── inverse.py
│   ├── io.py
│   ├── lattice.py
│   ├── noise.py
│   ├── pipeline.py
│   ├── plotting.py
│   ├── polar.py
│   ├── precision.py
│   ├── quantum.py
│   ├── signals.py
│   ├── topology.py
│   └── transform.py
├── tests/
├── examples/
├── docs/
└── outputs/
```

## Installation

Create an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate        # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
```

For optional Qiskit synthesis:

```bash
python -m pip install -e ".[quantum]"
```

## Run

Fast reproducibility profile:

```bash
qfmt --config configs/quick.yaml --output outputs/quick
```

Publication-scale profile:

```bash
qfmt --config configs/canonical.yaml --output outputs/canonical
```

The canonical profile is deliberately computationally expensive because it uses larger Monte Carlo, bootstrap and permutation ensembles.

## Generated outputs

Each run records:

```text
run_manifest.json
matrix_validation.json
polar_validation.json
coherent_validation.json
quantum_validation.json
precision_report.json
inverse_threshold_sweep.json
topology_classification.json
operator_witnesses.json
qiskit_synthesis.json
environment.json
concentration_monte_carlo.csv
quantum_noise_sweep.csv
qfmt_arrays.npz
figures/
```

`run_manifest.json` contains the configuration, UTC timestamp, software version, Git revision when available, SHA-256 hashes of the configuration and principal arrays, and key numerical residuals.

## Validation identities

The automated suite checks, among others,

\[
U_\varphi^*U_\varphi=I,
\qquad
F_\varphi\simeq U_\varphi H_\varphi,
\]

\[
p_\Omega^2=p_\Omega,
\qquad
R_\chi R_\chi^*=I_2,
\]

\[
R_\chi^*R_\chi=
U_\varphi^*(I_2\otimes p_\Omega)U_\varphi,
\]

and the unitarity and block-recovery identities of the Halmos dilation.

Run all tests with:

```bash
pytest
```

## Numerical interpretation

The canonical FMT matrix is close to numerical singularity in binary64 arithmetic. Results involving inversion must therefore always report:

- arithmetic precision;
- effective rank;
- SVD threshold;
- residual norm;
- solution norm;
- perturbation sensitivity.

The polar factor is stable because it is computed from the SVD and does not require forming \((F^*F)^{-1/2}\) by direct inversion.

## ResearchGate package

For ResearchGate, upload the ZIP as a **Data/Software** item and connect it to the FMT paper. Suggested title:

> QFMT Research Simulator: Reproducibility Code for the Fibonacci--Mellin Transform

Do not connect this package to *Structural Constraints from Finite-Rank Access Maps*: that paper has a distinct synthetic capacity figure and needs a separate, much smaller reproduction script.

## Certified numerics (v0.3.0)

`kappa(F_phi) = 4.70161841441e18` (certified, 40-120 digits). Double precision
therefore reports a wrong `sigma_min` and a wrong condition number, and does
**not** determine the polar factor `U_phi` of the exact frame: three legitimate
float64 constructions of the same matrix give polar factors that differ from
the certified one by 1.79, 1.70 and 0.71 in Frobenius norm. The coisometry
identities are unaffected -- they hold for any unitary.

```bash
python3 tools/certify_precision.py --digits 40 60 80 100 120 --json cert.json
# or, from the package:
python3 -c "from qfmt.precision import certify_polar; print(certify_polar().to_dict())"
```

`matrix_diagnostics` now labels its own float64 conditioning figures as
artefacts (`double_precision_note`) whenever `kappa > 1e12`, and the pipeline
writes `polar_certification.json` next to `precision_report.json`.

## Citing this software

Cite the software through `CITATION.cff` (GitHub renders a "Cite this
repository" button) **and** the associated paper, *The Fibonacci--Mellin
Transform: Vandermonde Non-Isometry, Polar Readout, and Coherent Rank-One
Reduction*.

GitHub does not mint DOIs. The citable, immutable artefact for this project is
the OSF deposit of the corresponding release archive; this repository is the
working mirror. When a release DOI exists, add it to `CITATION.cff` as
`doi:` and to the badge row above.

## License

Copyright © 2026 Pasquale Camelia. Distributed under CC BY-NC 4.0. See `LICENSE`.

## v0.2 — parametric API, scale readout, dashboard

## Interactive HTML (zero dependency, open in a browser)

Two standalone files in `interactive/` (double-click, work offline, no install):

- `interactive/QFMT_Console.html` — full tabbed console that runs the tool
  functions in-browser: signal analysis, multi-file comparison, transform &
  coefficient spectrum, and diagnostics (exact sigma_max via power iteration,
  exact algebraic identities; machine-precision SVD certification is reported
  from the Python `qfmt selfcheck`).
- `interactive/QFMT_Dashboard.html` — focused multi-signal comparison dashboard.

Both come preloaded with the example signals in `examples/signals/`. Drag your
own CSV (format `t,value`) into the page to analyse/compare it.


```python
from qfmt import FMT
f = FMT(n=10, r=5, base="phi")     # base: "phi" or any float > 1
f.self_check()                     # certify identities on this config
f.scale_readout(signal)            # gain-invariant scale readout (len == n)
f.reconstruct(coeffs)              # condition-aware (rank/threshold/residual)
```

CLI:
```bash
qfmt selfcheck --n 10 --r 5 --base phi
qfmt analyze signal.csv --n 10 --r 5
qfmt dashboard --out QFMT_Dashboard.html --signals examples/signals
qfmt --config configs/quick.yaml --output outputs/quick   # original pipeline (unchanged)
```

Interactive comparison dashboard: open `interactive/QFMT_Dashboard.html` in a
browser (zero dependency, offline, drag-and-drop CSV, live N/r/base).
