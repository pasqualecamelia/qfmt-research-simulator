"""Public parametric API (v0.2): the FMT object.

Wraps the *already validated* core (transform, polar, coherent) and exposes a
clean, parametric interface for arbitrary N, r and lattice base b>1, plus the
new gain-invariant scale readout, condition-aware reconstruction and per-config
self-check. The underlying numerics are unchanged from v0.1.x.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Union
import numpy as np
from numpy.typing import NDArray

from .transform import build_fmt_matrix, matrix_diagnostics
from .polar import polar_factor_svd
from .coherent import coherent_reduction
from .readout import scale_readout, ScaleReadout

CArr = NDArray[np.complex128]
PHI = (1.0 + math.sqrt(5.0)) / 2.0


def resolve_base(b: Union[str, float]) -> float:
    if isinstance(b, str):
        if b.strip().lower() in ("phi", "golden", "golden_ratio"):
            return PHI
        b = float(b)
    b = float(b)
    if not (b > 1.0):
        raise ValueError(f"lattice base must be > 1, got {b}")
    return b


@dataclass(frozen=True)
class ReconstructionReport:
    effective_rank: int
    threshold: float
    condition_number: float
    residual_norm: float
    solution_norm: float
    sensitivity: float
    def to_dict(self):
        return self.__dict__


class FMT:
    """Finite Fibonacci-/log-Mellin transform on a geometric lattice.

    Parameters: n (size), r (resolution; omega=1 at index r), base ('phi' or >1).
    """
    def __init__(self, n: int = 10, r: int = 5, base: Union[str, float] = "phi"):
        self.n, self.r = int(n), int(r)
        self.base = resolve_base(base)
        self._F = build_fmt_matrix(self.n, self.r, phi=self.base)
        self._U = None

    @property
    def matrix(self) -> CArr:
        return self._F

    def diagnostics(self):
        return matrix_diagnostics(self._F, name=f"FMT(n={self.n},r={self.r},base={self.base:.4f})")

    @property
    def condition_number(self) -> float:
        return self.diagnostics().condition_number

    def polar_unitary(self) -> CArr:
        if self._U is None:
            self._U, _, _ = polar_factor_svd(self._F)
        return self._U

    def transform(self, signal) -> CArr:
        s = np.asarray(signal, dtype=np.complex128).reshape(-1)
        if len(s) != self.n:
            raise ValueError(f"signal length {len(s)} != n={self.n}; window or resample first")
        return self._F @ s

    def scale_readout(self, signal) -> ScaleReadout:
        return scale_readout(self.transform(signal), self.r)

    def reconstruct(self, coeffs, rel_threshold: float = 1e-10,
                    threshold: Optional[float] = None):
        """Condition-aware truncated-SVD solve. Naive inverse is never used."""
        y = np.asarray(coeffs, dtype=np.complex128).reshape(-1)
        w, s, vh = np.linalg.svd(self._F, full_matrices=False)
        thr = threshold if threshold is not None else rel_threshold * s[0]
        mask = s > thr
        s_inv = np.where(mask, 1.0 / np.where(mask, s, 1.0), 0.0)
        x_hat = (vh.conj().T * s_inv) @ (w.conj().T @ y)
        resid = float(np.linalg.norm(self._F @ x_hat - y))
        keff = int(mask.sum())
        cond_eff = float(s[0] / s[mask][-1]) if keff else float("inf")
        yn = max(float(np.linalg.norm(y)), np.finfo(float).tiny)
        rep = ReconstructionReport(keff, float(thr), cond_eff, resid,
                                   float(np.linalg.norm(x_hat)), float(cond_eff * resid / yn))
        return x_hat, rep

    def coherent_reduction(self):
        """R_chi coisometry (requires n == 2r)."""
        if self.n != 2 * self.r:
            raise ValueError(f"coherent reduction needs n == 2r; got n={self.n}, r={self.r}")
        return coherent_reduction(self._F, r=self.r)

    def self_check(self) -> dict:
        d = self.diagnostics()
        U, H, _ = polar_factor_svd(self._F)
        out = {
            "config": {"n": self.n, "r": self.r, "base": self.base},
            "condition_number": d.condition_number,
            "numerical_rank": d.numerical_rank,
            "polar_unitarity_defect": float(np.linalg.norm(U.conj().T @ U - np.eye(self.n))),
            "polar_reconstruction_rel_error": float(
                np.linalg.norm(self._F - U @ H) / max(np.linalg.norm(self._F), 1e-300)),
        }
        if self.n == 2 * self.r:
            _, cdiag = self.coherent_reduction()
            out["coherent_coisometry_defect"] = cdiag.coisometry_fro
        out["pass"] = (out["polar_unitarity_defect"] < 1e-10
                       and out["polar_reconstruction_rel_error"] < 1e-10)
        return out
