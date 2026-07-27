from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class PolarDiagnostics:
    unitary_frobenius_defect: float
    unitary_spectral_defect: float
    positive_hermiticity_defect: float
    positive_min_eigenvalue: float
    reconstruction_frobenius_relative_error: float
    reconstruction_spectral_relative_error: float

    def to_dict(self) -> dict:
        return asdict(self)


def polar_factor_svd(matrix: ComplexArray) -> tuple[ComplexArray, ComplexArray, NDArray[np.float64]]:
    """Return U, H, s for A = U H using a numerically stable SVD.

    For A = W diag(s) V*, U = W V* and H = V diag(s) V*.
    """
    a = np.asarray(matrix, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("polar_factor_svd requires a square matrix")
    w, singular_values, vh = np.linalg.svd(a, full_matrices=True)
    unitary = np.asarray(w @ vh, dtype=np.complex128)
    v = vh.conj().T
    positive = np.asarray(v @ np.diag(singular_values) @ vh, dtype=np.complex128)
    return unitary, positive, np.asarray(singular_values, dtype=np.float64)


def polar_diagnostics(matrix: ComplexArray, unitary: Optional[ComplexArray] = None, positive: Optional[ComplexArray] = None) -> PolarDiagnostics:
    """Certify unitarity, positivity and the polar reconstruction A≈UH."""
    a = np.asarray(matrix, dtype=np.complex128)
    if unitary is None or positive is None:
        unitary, positive, _ = polar_factor_svd(a)
    identity = np.eye(unitary.shape[1], dtype=np.complex128)
    udef = unitary.conj().T @ unitary - identity
    herm_def = positive - positive.conj().T
    eigvals = np.linalg.eigvalsh((positive + positive.conj().T) / 2.0)
    reconstruction = unitary @ positive
    fro_denom = max(float(np.linalg.norm(a, ord="fro")), np.finfo(float).tiny)
    spec_denom = max(float(np.linalg.norm(a, ord=2)), np.finfo(float).tiny)
    return PolarDiagnostics(
        unitary_frobenius_defect=float(np.linalg.norm(udef, ord="fro")),
        unitary_spectral_defect=float(np.linalg.norm(udef, ord=2)),
        positive_hermiticity_defect=float(np.linalg.norm(herm_def, ord="fro")),
        positive_min_eigenvalue=float(np.min(eigvals)),
        reconstruction_frobenius_relative_error=float(np.linalg.norm(a - reconstruction, ord="fro") / fro_denom),
        reconstruction_spectral_relative_error=float(np.linalg.norm(a - reconstruction, ord=2) / spec_denom),
    )
