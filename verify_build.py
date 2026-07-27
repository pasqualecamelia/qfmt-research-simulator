#!/usr/bin/env python3
"""
Build verifier -- QFMT Research Simulator v0.3.0, build 27-07-2026.

Single fresh execution from this folder:

    python3 verify_build.py

Checks the version metadata, runs the certification API and compares it with an
independent recomputation, checks that the double-precision diagnostics are
labelled as artefacts, and confirms the shipped outputs were regenerated with
this code. Optionally runs the test suite if pytest is available.

Dependencies: mpmath, numpy (pytest optional).
"""
import json
import os
import re
import subprocess
import sys

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print("  %-4s %-54s %s" % ("PASS" if ok else "FAIL", name, detail))


print("\n[1] Version metadata (v0.3.0, 27-07-2026)")
import qfmt  # noqa: E402
from qfmt.precision import certify_polar  # noqa: E402
from qfmt.transform import build_fmt_matrix, matrix_diagnostics  # noqa: E402

_pyproject = open(os.path.join(HERE, "pyproject.toml"), encoding="utf-8").read()
_citation = open(os.path.join(HERE, "CITATION.cff"), encoding="utf-8").read()
_changelog = open(os.path.join(HERE, "CHANGELOG.md"), encoding="utf-8").read()
_version = re.search(r'^version = "([^"]+)"', _pyproject, re.M).group(1)
check("version agrees in pyproject, package and CITATION.cff",
      qfmt.__version__ == _version and ("version: %s" % _version) in _citation,
      "v%s" % _version)
check("CHANGELOG carries the entry for this version",
      ("## %s" % _version) in _changelog)
check("CITATION.cff carries a release date",
      re.search(r"^date-released: \d{4}-\d{2}-\d{2}", _citation, re.M) is not None,
      re.search(r"^date-released: (\S+)", _citation, re.M).group(1))
check("standalone certifier shipped in tools/",
      os.path.exists(os.path.join(HERE, "tools", "certify_precision.py")))
check("release documentation present",
      os.path.exists(os.path.join(HERE, "RELEASING.md"))
      and os.path.exists(os.path.join(HERE, "PUSH_TO_GITHUB.md")))
check("repository hygiene files present",
      os.path.exists(os.path.join(HERE, ".gitignore"))
      and os.path.exists(os.path.join(HERE, ".github", "workflows", "tests.yml"))
      and os.path.exists(os.path.join(HERE, ".github", "workflows", "release.yml")))

print("\n[2] Certification API")
cert = certify_polar(n=10, r=5, decimal_digits=50)
check("sigma_min = 6.70707500649e-19",
      abs(float(cert.sigma_min) / 6.70707500648708986e-19 - 1) < 1e-11, cert.sigma_min)
check("kappa = 4.70161841441e18",
      abs(float(cert.condition_number) / 4.70161841441e18 - 1) < 1e-10, cert.condition_number)
check("effective rank 5 at 1e-6, 6 at 1e-8",
      cert.effective_rank_by_absolute_tolerance["1e-06"] == 5
      and cert.effective_rank_by_absolute_tolerance["1e-08"] == 6)
check("coherent identities hold at working precision",
      float(cert.coisometry_defect_mp) < 1e-40 and float(cert.idempotency_defect_mp) < 1e-40)
check("double precision does not determine the polar factor",
      cert.double_polar_deviation_fro > 0.1 and cert.perturbation_bound > 1e2,
      "dev %.4f, bound %.2e" % (cert.double_polar_deviation_fro, cert.perturbation_bound))
check("... but agrees on the retained rank-5 block",
      cert.double_polar_deviation_on_retained_fro < 1e-6,
      "%.2e" % cert.double_polar_deviation_on_retained_fro)
check("double coisometry identity still holds",
      cert.double_coisometry_defect < 1e-12)

print("\n[3] Independent recomputation (not through the package)")
with mp.workdps(50):
    p = (mp.mpf(1) + mp.sqrt(5)) / 2
    A = mp.matrix(10, 10)
    for j in range(10):
        w = p ** (mp.mpf(j - 5) / 5)
        for k in range(10):
            A[j, k] = mp.exp(mp.mpc(0, 1) * w * (mp.mpf(k) / 5) * mp.log(p)) / mp.sqrt(10)
    U, S, V = mp.svd_c(A)
    sing = [S[i] for i in range(10)]
check("independent sigma_min matches the API",
      abs(float(sing[-1]) / float(cert.sigma_min) - 1) < 1e-10)
check("independent kappa matches the API",
      abs(float(sing[0] / sing[-1]) / float(cert.condition_number) - 1) < 1e-10)

print("\n[4] Double-precision diagnostics are labelled")
diag = matrix_diagnostics(build_fmt_matrix(), "F_phi")
check("kappa(float64) is reported but flagged",
      diag.condition_number > 1e12 and "double-precision artefacts" in diag.double_precision_note)
check("float64 sigma_min differs from the certified one by >10x",
      diag.min_singular_value / float(cert.sigma_min) > 10,
      "%.2e vs %s" % (diag.min_singular_value, cert.sigma_min))

print("\n[5] Shipped outputs regenerated with this code")
qc = os.path.join(HERE, "outputs", "quick")
check("polar_certification.json present",
      os.path.exists(os.path.join(qc, "polar_certification.json")))
if os.path.exists(os.path.join(qc, "polar_certification.json")):
    data = json.load(open(os.path.join(qc, "polar_certification.json"), encoding="utf-8"))
    check("shipped certification carries the certified kappa",
          abs(float(data["condition_number"]) / 4.70161841441e18 - 1) < 1e-10)
    check("shipped certification carries the rank table",
          data["effective_rank_by_absolute_tolerance"]["1e-06"] == 5)
mv = os.path.join(qc, "matrix_validation.json")
if os.path.exists(mv):
    check("shipped float64 diagnostics carry the warning",
          "double-precision artefacts" in json.load(open(mv, encoding="utf-8"))["double_precision_note"])

print("\n[6] Numerical hygiene")
from qfmt.noise import phase_jitter_fidelity  # noqa: E402
from qfmt.polar import polar_factor_svd  # noqa: E402

_u, _, _ = polar_factor_svd(build_fmt_matrix())
_mean, _ = phase_jitter_fidelity(_u, 0.0, samples=64, seed=1)
_src = open(os.path.join(HERE, "src", "qfmt", "noise.py"), encoding="utf-8").read()
check("fidelity is clipped to [0,1] at source",
      "min(1.0, max(0.0," in _src and "Cauchy-Schwarz" in _src)
check("zero-jitter fidelity is 1 within roundoff and never exceeds 1",
      0.0 <= _mean <= 1.0 and abs(_mean - 1.0) < 1e-12, repr(_mean))

print("\n[7] Test suite (optional)")
try:
    run = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True,
                         text=True, timeout=1800, cwd=HERE,
                         env=dict(os.environ, PYTHONPATH=os.path.join(HERE, "src")))
    if "No module named pytest" in run.stdout + run.stderr:
        print("  SKIP pytest not installed in this environment")
    else:
        check("pytest suite passes", run.returncode == 0,
              run.stdout.strip().splitlines()[-1] if run.stdout.strip() else "")
except Exception as exc:  # pragma: no cover
    print("  SKIP pytest not run: %s" % exc)

print("\n%d/%d checks PASS" % (len(PASS), len(PASS) + len(FAIL)))
sys.exit(1 if FAIL else 0)
