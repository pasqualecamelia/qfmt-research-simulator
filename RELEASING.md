# Releasing

The release is a gate, not a ceremony: nothing ships unless the whole chain
passes on the exact tree being tagged.

## 1. Version

Bump the version in **three** places, which must agree — `verify_build.py`
checks that they do:

| File | Field |
|---|---|
| `pyproject.toml` | `version = "X.Y.Z"` |
| `src/qfmt/__init__.py` | `__version__ = "X.Y.Z"` |
| `CITATION.cff` | `version:` and `date-released:` |

## 2. Changelog

Add the entry at the top of `CHANGELOG.md`. State what changed in the numbers,
not only in the code. If a previously published number is superseded, say so
explicitly and say what it was — the 0.3.0 entry is the model.

## 3. Regenerate the reference outputs

```bash
make quick        # rewrites outputs/quick, the committed reference set
```

Do this **only** at release time. Inspect the diff: a change in
`polar_certification.json` or in `matrix_validation.json` that you did not
intend is a finding, not noise.

## 4. Run the full gate locally

```bash
make dev
make test         # 25 tests
make gate         # verify_build.py: metadata, certification, outputs, pytest
make certify      # 40-120 digits; section 5b must report 7/7 invariants PASS
```

The certifier prints individual double-precision deviations. **They are not
reproducible across machines** — they depend on the BLAS/LAPACK build. Never
copy those individual values into a document; quote the invariant ranges that
section 5b checks.

## 5. Commit, tag, push

```bash
git commit -am "vX.Y.Z - <one line>"
git tag -a vX.Y.Z -m "vX.Y.Z - <one line>"
git push && git push origin vX.Y.Z
```

The tag triggers `.github/workflows/release.yml`, which re-runs pytest, the
certifier and the verifier on the tagged tree, then builds `make dist` and
attaches the archive, `SHA256SUMS.txt` and `certification.json` to the GitHub
Release. A red release workflow means the tag must be deleted and the problem
fixed — do not publish around it.

## 6. Deposit the citable copy

Upload `dist/qfmt-research-simulator-X.Y.Z.zip` and its SHA-256 to OSF, and
record the DOI in `CITATION.cff`. The papers cite the OSF deposit, never a
branch.
