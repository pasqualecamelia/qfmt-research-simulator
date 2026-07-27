from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import mpmath as mp
import numpy as np

from .constants import golden_ratio
from .transform import build_fmt_matrix


@dataclass(frozen=True)
class PrecisionRecord:
    decimal_digits: int
    min_singular_value: str
    max_singular_value: str
    condition_number: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_fmt_mpmath(n: int = 10, r: int = 5) -> mp.matrix:
    phi = (mp.mpf(1) + mp.sqrt(5)) / 2
    scale = 1 / mp.sqrt(n)
    out = mp.matrix(n, n)
    for j in range(n):
        omega = phi ** (mp.mpf(j - r) / r)
        for k in range(n):
            x = phi ** (mp.mpf(k) / r)
            out[j, k] = scale * mp.e ** (1j * omega * mp.log(x))
    return out


def high_precision_singular_spectrum(n: int = 10, r: int = 5, decimal_digits: int = 80) -> PrecisionRecord:
    """Compute the singular extrema using arbitrary precision mpmath SVD."""
    if decimal_digits < 30:
        raise ValueError("decimal_digits must be at least 30")
    with mp.workdps(decimal_digits):
        matrix = build_fmt_mpmath(n=n, r=r)
        _, s, _ = mp.svd(matrix)
        singular = [abs(s[i]) for i in range(len(s))]
        smax = max(singular)
        smin = min(singular)
        cond = smax / smin
        return PrecisionRecord(
            decimal_digits=decimal_digits,
            min_singular_value=mp.nstr(smin, decimal_digits // 2),
            max_singular_value=mp.nstr(smax, decimal_digits // 2),
            condition_number=mp.nstr(cond, decimal_digits // 2),
        )


def precision_sweep(digits: Iterable[int], n: int = 10, r: int = 5) -> list[PrecisionRecord]:
    return [high_precision_singular_spectrum(n=n, r=r, decimal_digits=int(d)) for d in digits]


# ---------------------------------------------------------------------------
# Multiprecision certification of the polar factor (v0.3.0)
#
# kappa(F_phi) ~ 4.7e18: double precision resolves neither the smallest
# singular values nor the polar unitary factor U_phi = W V* of the exact
# frame. The coisometry identities (R R* = I_2, rank P_chi = 2) hold for ANY
# unitary and are therefore precision-independent; the SPECIFIC U_phi and
# P_chi of this frame are certified only here.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolarCertification:
    decimal_digits: int
    sigma: list
    sigma_min: str
    sigma_max: str
    condition_number: str
    effective_rank_by_absolute_tolerance: dict
    coisometry_defect_mp: str
    idempotency_defect_mp: str
    double_sigma_min: float
    double_condition_number: float
    double_polar_deviation_fro: float
    double_polar_deviation_on_retained_fro: float
    double_pchi_deviation_fro: float
    double_coisometry_defect: float
    construction_perturbation_fro: float
    perturbation_bound: float
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


def _mp_to_np(matrix: mp.matrix) -> np.ndarray:
    return np.array([[complex(matrix[i, j]) for j in range(matrix.cols)]
                     for i in range(matrix.rows)])


def _coherent(unitary: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """R_chi = (I_2 (x) <Omega|) U and P_chi = R* R, sheet-major indexing."""
    omega = np.ones(r) / np.sqrt(r)
    readout = np.kron(np.eye(2), omega.reshape(1, r)) @ unitary
    return readout, readout.conj().T @ readout


def certify_polar(n: int = 10, r: int = 5, decimal_digits: int = 100) -> PolarCertification:
    """Certify the polar factor and the coherent projector in mpmath.

    Returns the exact singular data, the multiprecision defects of the
    coherent readout, and the measured deviation of the double-precision
    factor from the certified one.
    """
    if decimal_digits < 30:
        raise ValueError("decimal_digits must be at least 30")
    with mp.workdps(decimal_digits):
        exact = build_fmt_mpmath(n=n, r=r)
        u_mp, s_mp, v_mp = mp.svd_c(exact)
        sing = [s_mp[i] for i in range(n)]
        polar_mp = u_mp * v_mp
        bra = mp.matrix(2, n)
        for sheet in range(2):
            for j in range(r):
                bra[sheet, sheet * r + j] = 1 / mp.sqrt(r)
        readout_mp = bra * polar_mp
        pchi_mp = readout_mp.H * readout_mp
        coisometry = mp.nstr(mp.norm(readout_mp * readout_mp.H - mp.eye(2)), 6)
        idempotency = mp.nstr(mp.norm(pchi_mp * pchi_mp - pchi_mp), 6)
        sigma_str = [mp.nstr(s, 18) for s in sing]
        sigma_min_s = mp.nstr(sing[-1], 13)
        sigma_max_s = mp.nstr(sing[0], 20)
        cond_s = mp.nstr(sing[0] / sing[-1], 13)
        exact_np = _mp_to_np(exact)
        polar_np = _mp_to_np(polar_mp)
        sing_f = [float(s) for s in sing]

    ranks = {"%.0e" % tol: int(sum(1 for s in sing_f if s > tol))
             for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)}

    double = build_fmt_matrix(n=n, r=r)
    w64, s64, vh64 = np.linalg.svd(double)
    polar_64 = w64 @ vh64
    retained = vh64[:r].conj().T @ vh64[:r]
    _, pchi_mp_np = _coherent(polar_np, r)
    readout_64, pchi_64 = _coherent(polar_64, r)
    perturbation = float(np.linalg.norm(double - exact_np))

    return PolarCertification(
        decimal_digits=decimal_digits,
        sigma=sigma_str,
        sigma_min=sigma_min_s,
        sigma_max=sigma_max_s,
        condition_number=cond_s,
        effective_rank_by_absolute_tolerance=ranks,
        coisometry_defect_mp=coisometry,
        idempotency_defect_mp=idempotency,
        double_sigma_min=float(s64[-1]),
        double_condition_number=float(s64[0] / s64[-1]),
        double_polar_deviation_fro=float(np.linalg.norm(polar_64 - polar_np)),
        double_polar_deviation_on_retained_fro=float(
            np.linalg.norm((polar_64 - polar_np) @ retained)),
        double_pchi_deviation_fro=float(np.linalg.norm(pchi_64 - pchi_mp_np)),
        double_coisometry_defect=float(
            np.linalg.norm(readout_64 @ readout_64.conj().T - np.eye(2))),
        construction_perturbation_fro=perturbation,
        perturbation_bound=2.0 * perturbation / float(sing_f[-1]),
        note=("sigma_min and the condition number are NOT resolved in double "
              "precision, and the double-precision polar factor is not the "
              "polar factor of the exact frame: the deviation is O(1) and "
              "construction-dependent. The coisometry identities hold for any "
              "unitary and are therefore unaffected."),
    )
