# Changelog

## 0.3.0
Numerical-certification release. No new scientific claim; one correction of
status. The frame is exponentially ill-conditioned (kappa = 4.70161841441e18,
certified), so double precision resolves neither the smallest singular values
nor the polar factor of the exact frame.
- `precision.certify_polar(n, r, decimal_digits)`: multiprecision singular
  spectrum, effective rank by absolute tolerance, coherent readout defects in
  mpmath, and the measured deviation of the double-precision polar factor and
  of P_chi from the certified ones.
- `transform.matrix_diagnostics` now carries `double_precision_note`: above
  kappa = 1e12 the reported `min_singular_value` and `condition_number` are
  labelled as double-precision artefacts, not values of the exact matrix.
- Pipeline writes `polar_certification.json` alongside `precision_report.json`.
- `tools/certify_precision.py`: standalone certifier (one command, JSON out),
  three double-precision construction paths compared against 40-120 digits.
- Certified values: sigma_max = 3.153410735732771285..., sigma_min =
  6.70707500649e-19, kappa = 4.70161841441e18, effective rank 5 at absolute
  tolerance 1e-6 (6 at 1e-8). The previously reported double-precision
  sigma_min (~1e-17) and kappa (~1e17) were artefacts.
- What does NOT change: the coisometry identities R R* = I_2, rank P_chi = 2,
  dim ker R_chi = 8 hold for any unitary and at any precision.

## 0.2.0
Additive release: the validated v0.1 core, tests, methodology and quantum
constructions are unchanged. New on top:
- Parametric public API `FMT(n, r, base)` with arbitrary lattice base b>1
  (wraps the already-validated transform/polar/coherent numerics).
- Gain-invariant scale readout (two-sheet ratio) as a first-class result.
- Condition-aware reconstruction (truncated SVD; reports rank/threshold/
  residual/sensitivity; naive inverse never used).
- Real-signal input (CSV/WAV) with windowing for long signals.
- New CLI subcommands: `qfmt selfcheck`, `qfmt analyze`, `qfmt dashboard`
  (`qfmt --config ...` remains backward compatible -> runs the pipeline).
- Standalone in-browser tools (interactive/): QFMT_Console.html (full
  tabbed console: analyze, compare, transform, diagnostics) and
  QFMT_Dashboard.html (comparison dashboard):
  zero-dependency, offline, drag-and-drop CSV, live N/r/base.
- Bundled example signals (examples/signals/, incl. a CFRP acoustic-emission
  proxy). Test suite: 20 passed (14 original + 6 new).
- No new scientific claim. Same epistemic discipline: no frame-superiority.

# Changelog

## 0.1.1 — 2026-06-23

- Fixed direct execution from VS Code and from ``python run_qfmt.py``.
- The launcher now adds the local ``src`` directory to ``sys.path`` before importing ``qfmt``.
- Direct execution writes to ``outputs/quick_local`` so bundled reference outputs remain unchanged.


## 0.1.0 — 2026-06-23

- Rebuilt the original monolithic simulator as an installable Python package.
- Added exact canonical FMT construction and DFT control.
- Added stable SVD polar decomposition and reconstruction certification.
- Added truncated-SVD inverse threshold sweeps.
- Added arbitrary-precision singular-spectrum analysis.
- Added coherent rank-one projector and coisometric readout validation.
- Added POVM, Halmos dilation and four-qubit embedding.
- Added optional Qiskit synthesis report.
- Added quantum noise fidelity sweeps.
- Added Monte Carlo concentration benchmarks.
- Added noncommuting/commuting operator witnesses.
- Added repeated out-of-fold classification with bootstrap and permutation tests.
- Added configuration files, provenance manifests, hashes, tests and documentation.
