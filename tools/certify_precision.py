#!/usr/bin/env python3
"""
certify_precision.py  --  multiprecision certification of the finite
Fibonacci--Mellin frame F_phi (N=10, r=5).

Why this script exists
----------------------
The frame is exponentially ill-conditioned: kappa(F_phi) ~ 4.7e18. Double
precision therefore does NOT resolve the smallest singular values and does NOT
determine the polar unitary factor U_phi = W V* of the exact frame. Every
quantity below that is quoted in the paper is produced here in mpmath at a
declared number of decimal digits, and the double-precision values are reported
only as a comparison, never as the certified value.

What is exact and what is certified
-----------------------------------
  * The coisometry identities R R* = I_2, rank(P_chi) = 2, dim ker R = 8 are
    theorems valid for ANY unitary U and ANY unit register line: they are not
    affected by precision.
  * The SPECIFIC U_phi and P_chi of this frame are ill-conditioned objects and
    are certified only in multiprecision. This distinction is the point of the
    script.

Usage
-----
    python3 certify_precision.py [--digits 40 60 80 100 120] [--json out.json]

Dependencies: mpmath, numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys

import mpmath as mp
import numpy as np

N_DEFAULT, R_DEFAULT = 10, 5


# ----------------------------------------------------------------- exact side
def build_mp(n: int = N_DEFAULT, r: int = R_DEFAULT) -> mp.matrix:
    """F[j,k] = exp(i w_j u_k)/sqrt(n), w_j = phi^((j-r)/r), u_k = (k/r) log phi."""
    phi = (mp.mpf(1) + mp.sqrt(5)) / 2
    out = mp.matrix(n, n)
    for j in range(n):
        w = phi ** (mp.mpf(j - r) / r)
        for k in range(n):
            u = (mp.mpf(k) / r) * mp.log(phi)
            out[j, k] = mp.exp(mp.mpc(0, 1) * w * u) / mp.sqrt(n)
    return out


def mp_to_np(m: mp.matrix) -> np.ndarray:
    return np.array([[complex(m[i, j]) for j in range(m.cols)] for i in range(m.rows)])


def certify_at(digits: int, n: int = N_DEFAULT, r: int = R_DEFAULT) -> dict:
    """Full multiprecision record at the given number of decimal digits."""
    with mp.workdps(digits):
        A = build_mp(n, r)
        U, S, V = mp.svd_c(A)
        sing = [S[i] for i in range(n)]
        polar = U * V                       # unitary polar factor of A
        rec = {
            "decimal_digits": digits,
            "sigma": [mp.nstr(s, 18) for s in sing],
            "sigma_max": mp.nstr(sing[0], 20),
            "sigma_min": mp.nstr(sing[-1], 13),
            "condition_number": mp.nstr(sing[0] / sing[-1], 13),
            "frame_defect_fro": mp.nstr(mp.norm(A * A.H - mp.eye(n)), 8),
            "polar_unitarity_defect": mp.nstr(mp.norm(polar.H * polar - mp.eye(n)), 6),
            "polar_reconstruction_defect": mp.nstr(
                mp.norm(A - polar * (V.H * mp.diag(sing) * V)), 6),
        }
        return rec, mp_to_np(polar), [float(s) for s in sing]


# ------------------------------------------------------- coherent readout side
def coherent(U: np.ndarray, r: int = R_DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """R_chi = (I_2 (x) <Omega|) U  and  P_chi = R* R, sheet-major indexing."""
    omega = np.ones(r) / math.sqrt(r)
    bra = np.kron(np.eye(2), omega.reshape(1, r))
    R = bra @ U
    return R, R.conj().T @ R


# ------------------------------------------------------------- double side
def build_double_outer(n: int = N_DEFAULT, r: int = R_DEFAULT) -> np.ndarray:
    """Path A: float phi, u_k = (k/r) log phi, outer product."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    w = np.array([phi ** ((j - r) / r) for j in range(n)])
    u = np.array([(k / r) * math.log(phi) for k in range(n)])
    return np.exp(1j * np.outer(w, u)) / math.sqrt(n)


def build_double_lattice(n: int = N_DEFAULT, r: int = R_DEFAULT) -> np.ndarray:
    """Path C: the construction used by the research simulator --- the lattice
    x_k = phi^(k/r) is formed first and the logarithm taken afterwards."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    x = np.array([phi ** (k / r) for k in range(n)])
    w = np.array([phi ** ((j - r) / r) for j in range(n)])
    return np.exp(1j * np.outer(w, np.log(x))) / math.sqrt(n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--digits", type=int, nargs="+", default=[40, 60, 80, 100, 120])
    ap.add_argument("--json", default=None)
    ap.add_argument("-n", type=int, default=N_DEFAULT)
    ap.add_argument("-r", type=int, default=R_DEFAULT)
    args = ap.parse_args()
    n, r = args.n, args.r

    records, polars, spectra = [], {}, {}
    for d in sorted(args.digits):
        rec, pol, sig = certify_at(d, n, r)
        records.append(rec)
        polars[d] = pol
        spectra[d] = sig

    ref_d = max(polars)
    U_mp, sig_mp = polars[ref_d], spectra[ref_d]

    print("== 1. singular spectrum, multiprecision ==")
    print("  digits   sigma_max                sigma_min          kappa")
    for rec in records:
        print("  %6d   %-22s %-18s %s"
              % (rec["decimal_digits"], rec["sigma_max"][:22],
                 rec["sigma_min"], rec["condition_number"]))
    print("  stable across the whole sweep: %s"
          % (len({r_["sigma_min"] for r_ in records}) == 1))

    print("\n== 2. full spectrum at %d digits ==" % ref_d)
    for i, s in enumerate(records[-1]["sigma"]):
        print("  sigma_%d = %s" % (i, s))

    # ---- effective numerical rank, absolute tolerance, from the exact spectrum
    print("\n== 3. effective numerical rank (absolute tolerance, exact spectrum) ==")
    ranks = {}
    for tol in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 1e-16):
        ranks["%.0e" % tol] = int(sum(1 for s in sig_mp if s > tol))
        print("  tol %6.0e -> rank %d" % (tol, ranks["%.0e" % tol]))

    # ---- double precision comparison
    print("\n== 4. double precision vs certified value ==")
    with mp.workdps(ref_d):
        A_exact = build_mp(n, r)      # reference matrix at the reference precision
        A_round = mp_to_np(A_exact)   # path B: exactly rounded exact matrix
    A_outer = build_double_outer(n, r)  # path A: float construction
    dbl = {}
    A_lattice = build_double_lattice(n, r)
    for tag, A64 in (("float-construction", A_outer),
                     ("lattice-log-construction", A_lattice),
                     ("rounded-exact", A_round)):
        W, S64, Vh = np.linalg.svd(A64)
        U64 = W @ Vh
        _, P64 = coherent(U64, r)
        _, P_mp = coherent(U_mp, r)
        top5 = Vh[:r].conj().T @ Vh[:r]
        dbl[tag] = {
            "sigma_min": float(S64[-1]),
            "condition_number": float(S64[0] / S64[-1]),
            "polar_deviation_fro": float(np.linalg.norm(U64 - U_mp)),
            "polar_deviation_on_top5_fro": float(np.linalg.norm((U64 - U_mp) @ top5)),
            "pchi_deviation_fro": float(np.linalg.norm(P64 - P_mp)),
            "construction_perturbation_fro": float(np.linalg.norm(A64 - A_round)),
            "coisometry_defect": float(np.linalg.norm(
                coherent(U64, r)[0] @ coherent(U64, r)[0].conj().T - np.eye(2))),
        }
        v = dbl[tag]
        print("  [%s]" % tag)
        print("    sigma_min(64) = %.3e   kappa(64) = %.3e   (certified: %s , %s)"
              % (v["sigma_min"], v["condition_number"],
                 records[-1]["sigma_min"], records[-1]["condition_number"]))
        print("    ||U_64 - U_mp||_F           = %.6f" % v["polar_deviation_fro"])
        print("    ... restricted to top-%d subspace = %.3e" % (r, v["polar_deviation_on_top5_fro"]))
        print("    ||P_chi,64 - P_chi,mp||_F   = %.6f" % v["pchi_deviation_fro"])
        print("    coisometry defect (64)      = %.3e  (identity holds regardless)"
              % v["coisometry_defect"])

    # ---- perturbation bound explaining the O(1) deviation
    eps = max(v["construction_perturbation_fro"] for v in dbl.values())
    bound = 2 * eps / float(sig_mp[-1])
    print("\n== 5. why double precision cannot determine U_phi ==")
    print("  ||E||_F of a double-precision construction  ~ %.2e" % eps)
    print("  perturbation bound  2||E||_F / sigma_min    ~ %.2e  (no control at O(1))" % bound)

    # ---- environment-independent invariants
    #
    # NOTE. The individual deviations printed in section 4 are NOT reproducible
    # across machines: they depend on the BLAS/LAPACK implementation used by
    # numpy, on the rounding path of the construction, and on the compiler.
    # Two independent runs of this same script on different hosts have given,
    # for the three constructions, 1.79/1.70/0.71 and 1.86/1.64/0.68. That
    # spread is the phenomenon, not an error. What IS reproducible, and what
    # the paper quotes, is the following set of invariants.
    devs = [v["polar_deviation_fro"] for v in dbl.values()]
    pdev = [v["pchi_deviation_fro"] for v in dbl.values()]
    rets = [v["polar_deviation_on_top5_fro"] for v in dbl.values()]
    cois = [v["coisometry_defect"] for v in dbl.values()]
    invariants = {
        "polar_deviation_is_order_one": all(0.5 <= d <= 3.0 for d in devs),
        "pchi_deviation_is_order_one_tenth": all(0.05 <= d <= 1.0 for d in pdev),
        "retained_block_agrees_to_1e9": all(d < 1e-9 for d in rets),
        "coisometry_identity_holds_in_double": all(c < 1e-12 for c in cois),
        "double_sigma_min_wrong_by_at_least_one_decade":
            all(v["sigma_min"] / float(sig_mp[-1]) > 5 for v in dbl.values()),
        "perturbation_bound_is_order_1e3": 1e2 < bound < 1e4,
        "multiprecision_values_stable_over_the_sweep":
            len({r_["sigma_min"] for r_ in records}) == 1,
    }
    print("\n== 5b. environment-independent invariants (these are what the paper quotes) ==")
    print("  deviations measured here: U %s | P_chi %s"
          % (", ".join("%.2f" % d for d in devs), ", ".join("%.2f" % d for d in pdev)))
    print("  (individual values are NOT reproducible across BLAS/LAPACK builds)")
    for k, v in invariants.items():
        print("  [%s] %s" % ("PASS" if v else "FAIL", k))
    if not all(invariants.values()):
        sys.stderr.write("environment-independent invariants FAILED\n")

    # ---- exactness of the coisometry identities, evaluated in mpmath
    with mp.workdps(ref_d):
        A = build_mp(n, r)
        U, S, V = mp.svd_c(A)
        Pol = U * V
        bra = mp.matrix(2, n)
        for s_ in range(2):
            for j in range(r):
                bra[s_, s_ * r + j] = 1 / mp.sqrt(r)
        Rm = bra * Pol
        Pm = Rm.H * Rm
        coi = mp.norm(Rm * Rm.H - mp.eye(2))
        idem = mp.norm(Pm * Pm - Pm)
        trace = mp.fsum([Pm[i, i] for i in range(n)]).real
    coherent_mp = {"coisometry_defect": mp.nstr(coi, 6),
                   "idempotency_defect": mp.nstr(idem, 6),
                   "trace": mp.nstr(trace, 20)}
    print("\n== 6. coherent readout, certified factor (all in mpmath at %d digits) ==" % ref_d)
    print("  ||R R* - I_2||_F      = %s" % coherent_mp["coisometry_defect"])
    print("  ||P^2 - P||_F         = %s" % coherent_mp["idempotency_defect"])
    print("  trace P_chi           = %s   (= rank, projector)" % coherent_mp["trace"])

    out = {
        "frame": {"n": n, "r": r},
        "multiprecision": records,
        "effective_rank_absolute_tolerance": ranks,
        "double_precision_comparison": dbl,
        "perturbation_bound_2eps_over_sigma_min": bound,
        "environment_independent_invariants": invariants,
        "coherent_readout_multiprecision": coherent_mp,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "mpmath": mp.__version__,
            "platform": platform.platform(),
        },
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, sort_keys=True)
        print("\nwritten: %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
