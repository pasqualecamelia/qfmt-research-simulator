from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class ReconstructionResult:
    method: str
    threshold: float
    effective_rank: int
    relative_error: float
    residual_norm: float
    solution_norm: float

    def to_dict(self) -> dict:
        return asdict(self)


def svd_pseudoinverse(matrix: ComplexArray, rcond: float = 1e-12) -> tuple[ComplexArray, int]:
    """Return a thresholded Moore--Penrose pseudoinverse and effective rank."""
    if rcond <= 0:
        raise ValueError("rcond must be positive")
    a = np.asarray(matrix, dtype=np.complex128)
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    cutoff = rcond * s[0]
    keep = s > cutoff
    inv_s = np.zeros_like(s)
    inv_s[keep] = 1.0 / s[keep]
    pinv = vh.conj().T @ np.diag(inv_s) @ u.conj().T
    return np.asarray(pinv, dtype=np.complex128), int(np.sum(keep))


def reconstruct(matrix: ComplexArray, data: ComplexArray, reference: ComplexArray, rcond: float) -> ReconstructionResult:
    pinv, rank = svd_pseudoinverse(matrix, rcond=rcond)
    estimate = pinv @ data
    ref_norm = max(float(np.linalg.norm(reference)), np.finfo(float).tiny)
    return ReconstructionResult(
        method="TSVD",
        threshold=float(rcond),
        effective_rank=rank,
        relative_error=float(np.linalg.norm(estimate - reference) / ref_norm),
        residual_norm=float(np.linalg.norm(matrix @ estimate - data)),
        solution_norm=float(np.linalg.norm(estimate)),
    )


def threshold_sweep(matrix: ComplexArray, data: ComplexArray, reference: ComplexArray, thresholds: Iterable[float]) -> list[ReconstructionResult]:
    return [reconstruct(matrix, data, reference, float(t)) for t in thresholds]
