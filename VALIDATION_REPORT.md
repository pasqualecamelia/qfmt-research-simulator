# Validation report — QFMT Research Simulator v0.1.0

Date: 2026-06-23

## Automated verification

The package was installed in editable mode and the full automated test suite completed successfully:

```text
14 passed
```

The tests cover:

- FMT and DFT construction;
- FMT conditioning diagnostics;
- SVD polar decomposition and reconstruction;
- thresholded pseudoinverse;
- coherent projector and coisometry identities;
- POVM, four-qubit embedding and Halmos dilation;
- arbitrary-precision singular spectrum;
- quantum-noise sweeps;
- noncommuting versus commuting operator witnesses;
- Monte Carlo and statistical benchmark execution;
- complete pipeline execution and artifact generation.

## Quick-profile numerical results

The checked quick profile is `configs/quick.yaml`.

Principal deterministic residuals:

| Quantity | Result |
|---|---:|
| float64 condition number of \(F_\varphi\) | \(1.4829343\times10^{17}\) |
| 60-digit condition number | \(4.7016184\times10^{18}\) |
| polar reconstruction relative error | \(6.83\times10^{-16}\) |
| coherent-readout coisometry defect | \(3.92\times10^{-16}\) |
| Halmos-dilation unitarity defect | \(7.73\times10^{-15}\) |
| four-qubit embedding unitarity defect | \(2.47\times10^{-15}\) |
| POVM completeness defect | \(2.47\times10^{-15}\) |

The precision comparison confirms that binary64 substantially under-resolves the smallest singular value. Direct inversion is therefore excluded from the certified workflow.

### v0.3.0 — the polar factor is not determined in double precision

`precision.certify_polar` (and the standalone `tools/certify_precision.py`)
measure how far the double-precision polar factor is from the certified one.
The result is not a rounding detail:

| Quantity | Result |
|---|---:|
| certified \(\sigma_{\min}\) (40–120 digits, identical) | \(6.70707500649\times10^{-19}\) |
| certified \(\kappa\) | \(4.70161841441\times10^{18}\) |
| effective rank, absolute tolerance \(10^{-6}\) | 5 (6 at \(10^{-8}\)) |
| \(\|U^{(64)}_\varphi-U^{(120)}_\varphi\|_F\), three float constructions | 1.79 / 1.70 / 0.71 |
| \(\|P^{(64)}_\chi-P^{(120)}_\chi\|_F\) | 0.40 / 0.39 / 0.15 |
| same deviation restricted to the retained rank-5 block | \(\leq10^{-10}\) |
| perturbation bound \(2\|E\|_F/\sigma_{\min}\) | \(\sim10^{3}\) |
| coisometry defect, mpmath at 60 digits | \(1.1\times10^{-60}\) |

Reading: the coisometry identities \(R R^*=I_2\), \(\operatorname{rank}P_\chi=2\),
\(\dim\ker R_\chi=8\) hold for **any** unitary and are satisfied at every
precision, in double as well. What double precision does not deliver is the
identification of the computed unitary with the polar factor of the exact
frame. Any statement about the *specific* \(U_\varphi\) or \(P_\chi\) must be
taken from the multiprecision certification.

## Exploratory benchmark result

For the bundled synthetic noncommuting-versus-commuting classification task:

| Transform | AUC |
|---|---:|
| FMT | 0.9094 |
| DFT control | 0.9998 |

The DFT control outperforms FMT on this synthetic task. The software records this result without reinterpretation. It therefore supplies a falsifiable benchmark protocol rather than a built-in claim of FMT superiority.

The quick profile uses only 20 permutations, so its minimum attainable permutation p-value is \(1/21\approx0.0476\). Publication-scale inference must use `configs/canonical.yaml` or a preregistered configuration with a larger ensemble.

## Scope decision

Validated as reproducibility software for:

- finite FMT construction;
- conditioning and precision diagnostics;
- polar unitarization;
- coherent rank-one reduction;
- finite-dimensional quantum embeddings and dilations;
- controlled numerical benchmarks.

Not validated as evidence of:

- quantum computational speed-up;
- physical topological order;
- experimental entanglement;
- superiority of FMT over DFT on external data.

Those claims require independent datasets or microscopic simulations beyond the bundled synthetic generators.

## Release status

The repository is technically complete for a v0.1.0 research-software release and for upload to ResearchGate as a Data/Software item connected to the FMT paper.

---

## v0.2.0 addendum

The v0.1 validation above is unchanged. The v0.2 additions are purely additive
(parametric API, scale readout, condition-aware reconstruction, CSV/WAV I/O,
CLI subcommands, in-browser dashboard) and introduce no new scientific claim.

- Full suite after v0.3.0: **25 passed** (20 previous + 5 certification tests).
- Full suite after v0.2 additions: **20 passed** (14 original + 6 new API tests).
- The parametric `FMT(10,5,'phi').self_check()` reproduces the certified
  canonical residuals exactly: polar reconstruction 6.83e-16, coherent
  coisometry 3.92e-16, float64 condition number 1.4829343e17, numerical rank 8.
- The in-browser dashboard engine (JavaScript) reproduces the Python scale
  readouts to four decimals on the bundled example signals.

Scope unchanged: still *not* validated as evidence of quantum speed-up,
physical topological order, experimental entanglement, or FMT superiority over
DFT on external data.
