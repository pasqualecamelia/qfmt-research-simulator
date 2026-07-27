# Methodological ledger

## Level A — deterministic numerical identities

The following are directly testable for the specified finite matrices:

- construction of the golden lattice and FMT matrix;
- singular spectrum and condition number at stated precision;
- SVD polar factor and polar reconstruction;
- coherent projector identities;
- coisometric readout identities;
- POVM completeness;
- Halmos dilation unitarity and block recovery.

## Level B — numerical conditioning studies

Reconstruction results depend on arithmetic precision, noise and singular-value threshold.
Every result must include those settings. A binary64 inverse of the canonical FMT matrix is
not treated as a stable reference result.

## Level C — exploratory model comparisons

The synthetic braid/control classification is a software benchmark only. It does not
establish that measured data contain a topological phase. A physical claim requires an
independent microscopic simulator or experimental dataset, preregistered controls and an
external validation cohort.

## No quantum-speedup claim

The package constructs finite unitary embeddings and optional circuit decompositions. It
does not provide an asymptotically fast QFMT circuit and makes no speedup claim.
