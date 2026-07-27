# Uploading this repository to GitHub

Everything here is ready to push. Nothing in these steps changes the science;
they are repository mechanics. Commands assume you are in the folder that
contains `pyproject.toml`.

---

## 0. Before you start: two decisions

**a. Repository name and owner.** The files currently assume

    https://github.com/pasqualecamelia/qfmt-research-simulator

If you choose a different name or account, change it in three places:
`CITATION.cff` (`repository-code`, `url`), the three badge URLs at the top of
`README.md`, and the clone line in the README quickstart. Nothing else
hard-codes the URL.

**b. Licence.** The repository ships **CC BY-NC 4.0**, matching the rest of the
QGT record. Two things follow from that choice, and you should decide with them
in view rather than by default:

* CC licences are not written for software: they say nothing about patents,
  warranty disclaimers, or source distribution. Creative Commons itself
  recommends against using them for code.
* NC is not an OSI-approved open-source licence. GitHub will display "custom
  licence", the repository will not appear in open-source listings, and some
  downstream tooling treats it as all-rights-reserved.

If you want to keep non-commercial terms *and* a licence written for software,
the drop-in replacement is **PolyForm Noncommercial 1.0.0**. If you want
maximum reach for the code while keeping the papers non-commercial, the usual
split is **code under MIT or Apache-2.0, prose and figures under CC BY-NC 4.0**,
stated in two paragraphs in `LICENSE`. Changing it later is possible but noisy;
deciding now is cheaper. To switch: replace `LICENSE`, then update the `license`
field in `pyproject.toml`, the `license` field in `CITATION.cff`, and the badge
in `README.md`.

---

## 1. Create the repository

On github.com: **New repository** → name `qfmt-research-simulator`, visibility
**Public**, **do not** initialise with README, .gitignore or licence (they are
already here).

---

## 2. First commit and push

```bash
git init
git branch -M main
git add .
git commit -m "QFMT Research Simulator v0.3.0

Multiprecision certification of the polar factor; double-precision
diagnostics labelled as artefacts; fidelity clipped at source."
git remote add origin https://github.com/pasqualecamelia/qfmt-research-simulator.git
git push -u origin main
```

If `git push` asks for a password, use a **personal access token**
(Settings → Developer settings → Tokens) or the GitHub CLI (`gh auth login`),
not your account password: GitHub removed password authentication for git.

Check the **Actions** tab: the `tests` workflow runs pytest on Python
3.10/3.11/3.12 and a `gate` job that runs the certifier and `verify_build.py`.
Both should be green on the first push.

---

## 3. Tag the release

```bash
git tag -a v0.3.0 -m "v0.3.0 - certification release"
git push origin v0.3.0
```

The tag triggers `.github/workflows/release.yml`, which re-runs the whole gate
on the tagged tree and, only if it passes, creates the GitHub Release with
three attachments: the source archive, `SHA256SUMS.txt`, and
`certification.json`.

---

## 4. Make it citable

GitHub does not mint DOIs. The normal route is the Zenodo integration
(Zenodo → Settings → GitHub → toggle the repository → then push a tag), but
that channel is currently unavailable for this account.

The working arrangement is therefore:

* **GitHub** — the working mirror: history, CI, issues, releases;
* **OSF** — the citable artefact: upload the release archive
  (`dist/qfmt-research-simulator-0.3.0.zip`) together with its SHA-256, and
  cite *that* in the papers. It is immutable and versioned; a branch is neither.

Once the OSF DOI exists, add it to `CITATION.cff`:

```yaml
doi: "10.17605/OSF.IO/XXXXX"
```

Optionally also archive the repository in **Software Heritage**
(`https://archive.softwareheritage.org/save/`), which gives a permanent SWHID
— useful for long-term reference, but it is not a DOI.

---

## 5. Repository hygiene, already applied

* `.gitignore` — caches, build artefacts, `outputs/quick_local/`,
  `outputs/canonical/`, `certification.json`.
* `.gitattributes` — LF line endings; PNG/PDF/NPZ/ZIP marked binary.
* `outputs/quick` **is** committed: it is the reference set that
  `VALIDATION_REPORT.md` and `verify_build.py` check against. Policy:
  regenerate it only when preparing a release tag (`make quick`), never as a
  side effect of ordinary commits — otherwise every commit carries binary diffs.
* `checksums_sha256.txt` and `originals_pre_270726/` were **removed** from the
  tracked tree on purpose. In a distributed zip they are provenance; in a git
  repository the history is the provenance, and a checksum file goes stale at
  the first commit. Release checksums are produced by `make dist` and attached
  to the Release instead.
* `verify_build_270726.py` was renamed `verify_build.py`: dated filenames
  belong to release archives, not to a branch.

## 6. What is deliberately not in CI

There is no blocking lint job. Run with current `ruff`, the historical modules
report about 150 stylistic findings (percent-formatting, typing-module aliases,
import ordering) that predate those rules. Rewriting them would be a large
diff with no scientific content and a real risk of touching numerics, so
`pyproject.toml` pins `ruff` to the correctness core (`E4`, `E7`, `E9`, `F`)
and lint stays a manual `make lint`. Under that selection the remaining
findings are cosmetic and confined to legacy modules.
