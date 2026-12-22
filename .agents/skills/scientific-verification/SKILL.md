---
name: scientific-verification
description: Verify numerical claims, derivations and reproducibility before acceptance.
---
1. Define claim, assumptions, units and falsification criterion.
2. Reproduce baseline; record revision, environment, seeds and input hashes.
3. Compare analytic limits, null models and independent implementations where feasible.
4. Check convergence, precision, conditioning and sensitivity. Use multiprecision for canonical FMT certification.
5. Run make test and make gate; make certify for precision-sensitive claims. Record actual exit statuses and artifacts.
6. Classify claims as supported under assumptions, contradicted, inconclusive or not tested. Distinguish synthetic and empirical evidence.
7. Seek independent review; disclose if unavailable.
