from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .constants import golden_ratio
from .lattice import golden_frequencies, golden_lattice

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class MatrixDiagnostics:
    name: str
    shape: tuple[int, int]
    numerical_rank: int
    rank_tolerance: float
    condition_number: float
    min_singular_value: float
    max_singular_value: float
    frobenius_unitarity_defect: float
    spectral_unitarity_defect: float
    gram_hermiticity_defect: float
    gram_eigenvalues: list[float]
    double_precision_note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def build_fmt_matrix(
    n: int = 10,
    r: int = 5,
    phi: Optional[float] = None,
    normalize: bool = True,
) -> ComplexArray:
    """Construct the finite Fibonacci--Mellin analysis matrix.

    F[j,k] = exp(i ω_j log x_k) / sqrt(n),
    x_k = φ^(k/r), ω_j = φ^((j-r)/r).
    """
    p = golden_ratio() if phi is None else float(phi)
    x = golden_lattice(n=n, r=r, phi=p)
    omega = golden_frequencies(n=n, r=r, phi=p)
    phase = np.outer(omega, np.log(x))
    scale = 1.0 / math.sqrt(n) if normalize else 1.0
    return np.asarray(scale * np.exp(1j * phase), dtype=np.complex128)


def build_dft_matrix(n: int = 10) -> ComplexArray:
    """Return the unitary n-point DFT matrix with y = D x convention."""
    if n <= 0:
        raise ValueError("n must be positive")
    j, k = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.asarray(np.exp(-2j * np.pi * j * k / n) / math.sqrt(n), dtype=np.complex128)


def matrix_diagnostics(
    matrix: ComplexArray,
    name: str,
    rank_tolerance: Optional[float] = None,
) -> MatrixDiagnostics:
    """Return deterministic conditioning and unitarity diagnostics."""
    a = np.asarray(matrix, dtype=np.complex128)
    if a.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    singular_values = np.linalg.svd(a, compute_uv=False)
    if rank_tolerance is None:
        rank_tolerance = max(a.shape) * np.finfo(np.float64).eps * singular_values[0]
    rank = int(np.sum(singular_values > rank_tolerance))
    condition = float(singular_values[0] / singular_values[-1]) if singular_values[-1] else float("inf")
    gram = a.conj().T @ a
    gram_h = (gram + gram.conj().T) / 2.0
    eigvals = np.linalg.eigvalsh(gram_h)
    identity = np.eye(a.shape[1], dtype=np.complex128)
    defect = gram - identity
    return MatrixDiagnostics(
        name=name,
        shape=(int(a.shape[0]), int(a.shape[1])),
        numerical_rank=rank,
        rank_tolerance=float(rank_tolerance),
        condition_number=condition,
        min_singular_value=float(singular_values[-1]),
        max_singular_value=float(singular_values[0]),
        frobenius_unitarity_defect=float(np.linalg.norm(defect, ord="fro")),
        spectral_unitarity_defect=float(np.linalg.norm(defect, ord=2)),
        gram_hermiticity_defect=float(np.linalg.norm(gram - gram.conj().T, ord="fro")),
        gram_eigenvalues=[float(v) for v in eigvals],
        double_precision_note=(
            "condition number above 1e12: min_singular_value and "
            "condition_number are double-precision artefacts, not the "
            "values of the exact matrix; use precision.certify_polar"
            if condition > 1e12 else ""
        ),
    )
