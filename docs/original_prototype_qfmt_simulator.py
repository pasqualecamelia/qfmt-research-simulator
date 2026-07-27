#!/usr/bin/env python3
"""
qfmt_simulator.py

Fibonacci--Mellin Transform (FMT) / Quantum FMT simulator.

This script is deliberately self-contained and uses only numpy/scipy/matplotlib.
It builds:
  - the finite 10-node Fibonacci--Mellin matrix F_phi;
  - its Gram matrix G = F^* F and conditioning diagnostics;
  - the polar-unitarized QFMT gate U_phi = F_phi (F_phi^* F_phi)^(-1/2);
  - a 4-qubit embedding of U_phi as a 16 x 16 unitary;
  - a POVM associated with the non-orthogonal Mellin frame;
  - an optional Halmos block-encoding of the original non-unitary F_phi;
  - benchmark comparisons with the DFT on harmonic, log-periodic, golden-scale,
    and Fibonacci-driven toy signals;
  - an Artin-phase diagnostic Delta phi_j = arg(y_{j+1}/y_j) for
    Fibonacci-braid/topological proxy signals versus commuting/trivial controls.

The code is intended for reproducible numerical experiments supporting a DSP paper.
It is not a proof of a quantum speed-up and does not claim a fast quantum circuit.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import linalg, signal as scipy_signal

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]


@dataclass
class MatrixDiagnostics:
    name: str
    shape: Tuple[int, int]
    rank: int
    condition_number: float
    frobenius_unitarity_defect: float
    spectral_unitarity_defect: float
    min_singular_value: float
    max_singular_value: float
    gram_eigenvalues: List[float]


@dataclass
class SpectrumMetrics:
    name: str
    transform: str
    top1_energy_fraction: float
    top3_energy_fraction: float
    spectral_entropy: float
    gini: float
    reconstruction_error: Optional[float]


@dataclass
class ArtinPhaseMetrics:
    """Metrics for the Artin phase diagnostic.

    The Artin phase is the unwrapped adjacent phase ratio
        Delta phi_j = arg(y_{j+1}/y_j),
    computed from transform coefficients y.  The target vector is the
    golden-frequency progression phi^((j-r)/r), j=0,...,N-2, compared
    up to affine rescaling.
    """

    name: str
    transform: str
    target_r2: float
    target_corr: float
    monotonicity_fraction: float
    residual_rms: float
    phase_total_variation: float
    mean_abs_increment: float
    slope: float
    intercept: float
    artin_phase: List[float]
    fitted_phase: List[float]
    target: List[float]


@dataclass
class SimulatorSummary:
    phi: float
    N: int
    r: int
    fmt_diagnostics: MatrixDiagnostics
    qfmt_diagnostics: MatrixDiagnostics
    embedded_qfmt_diagnostics: MatrixDiagnostics
    povm_completeness_error: float
    povm_min_effect_eigenvalue: float
    block_encoding_unitarity_error: float
    block_encoding_scale_beta: float
    benchmark_metrics: List[SpectrumMetrics]
    artin_phase_metrics: List[ArtinPhaseMetrics]


def golden_ratio() -> float:
    return (1.0 + math.sqrt(5.0)) / 2.0


def build_golden_lattice(N: int = 10, r: int = 5, phi: Optional[float] = None) -> RealArray:
    """Return x_k = phi^(k/r), k=0,...,N-1."""
    if phi is None:
        phi = golden_ratio()
    k = np.arange(N, dtype=float)
    return np.asarray(phi ** (k / r), dtype=np.float64)


def build_golden_frequencies(N: int = 10, r: int = 5, phi: Optional[float] = None) -> RealArray:
    """Return omega_j = phi^((j-r)/r), j=0,...,N-1.

    This centers the frequency index around j=r for the canonical N=2r lattice.
    """
    if phi is None:
        phi = golden_ratio()
    j = np.arange(N, dtype=float)
    return np.asarray(phi ** ((j - r) / r), dtype=np.float64)


def build_fmt_matrix(N: int = 10, r: int = 5, phi: Optional[float] = None) -> ComplexArray:
    """Build the finite Fibonacci--Mellin matrix.

    F[j,k] = exp(i * omega_j * log(x_k)) / sqrt(N),
    where x_k = phi^(k/r), omega_j = phi^((j-r)/r).
    """
    if phi is None:
        phi = golden_ratio()
    x = build_golden_lattice(N, r, phi)
    omega = build_golden_frequencies(N, r, phi)
    phase = np.outer(omega, np.log(x))
    return np.exp(1j * phase).astype(np.complex128) / math.sqrt(N)


def build_dft_matrix(N: int = 10) -> ComplexArray:
    """Unitary DFT matrix with convention y = D x."""
    j, k = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.exp(-2j * np.pi * j * k / N).astype(np.complex128) / math.sqrt(N)


def matrix_diagnostics(A: ComplexArray, name: str, tol: float = 1e-10) -> MatrixDiagnostics:
    s = np.linalg.svd(A, compute_uv=False)
    gram = A.conj().T @ A
    evals = np.linalg.eigvalsh((gram + gram.conj().T) / 2.0)
    I = np.eye(A.shape[1], dtype=np.complex128)
    defect = gram - I if gram.shape == I.shape else np.zeros_like(gram)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    return MatrixDiagnostics(
        name=name,
        shape=tuple(A.shape),
        rank=int(np.sum(s > tol)),
        condition_number=cond,
        frobenius_unitarity_defect=float(np.linalg.norm(defect, ord="fro")),
        spectral_unitarity_defect=float(np.linalg.norm(defect, ord=2)),
        min_singular_value=float(s[-1]),
        max_singular_value=float(s[0]),
        gram_eigenvalues=[float(x) for x in evals],
    )


def inverse_sqrt_hermitian(G: ComplexArray, eps: float = 1e-14, regularize: bool = True) -> ComplexArray:
    """Compute a numerically safe G^{-1/2} for a Hermitian frame operator.

    The canonical N=10 FMT is intentionally very ill-conditioned. In exact arithmetic
    the Gram matrix is positive definite; in double precision its smallest eigenvalues
    may appear as tiny negative numbers. We clip these numerical artifacts. If
    regularize=True, eigenvalues below eps are lifted to eps, yielding a stable
    regularized inverse square root for simulation.
    """
    Gh = (G + G.conj().T) / 2.0
    evals, evecs = np.linalg.eigh(Gh)
    if np.min(evals) < -100 * eps:
        # Still allow regularisation, but the warning is encoded by the diagnostics.
        pass
    if regularize:
        evals_safe = np.maximum(evals, eps)
    else:
        evals_safe = np.where(evals > eps, evals, np.inf)
    return (evecs @ np.diag(evals_safe ** -0.5) @ evecs.conj().T).astype(np.complex128)


def sqrt_hermitian(G: ComplexArray, eps: float = 0.0) -> ComplexArray:
    """Compute the positive square root of a positive semidefinite Hermitian matrix."""
    Gh = (G + G.conj().T) / 2.0
    evals, evecs = np.linalg.eigh(Gh)
    evals = np.maximum(evals, eps)
    return (evecs @ np.diag(np.sqrt(evals)) @ evecs.conj().T).astype(np.complex128)


def polar_unitarization(F: ComplexArray) -> ComplexArray:
    """Return the unitary polar/SVD factor U of F.

    In exact arithmetic U = F (F^* F)^(-1/2). For the canonical N=10 FMT,
    F is extremely ill-conditioned in double precision, so we compute the same
    unitary factor robustly from the SVD: F = W S V^*, U = W V^*.
    """
    W, _s, Vh = np.linalg.svd(F, full_matrices=True)
    return (W @ Vh).astype(np.complex128)


def embed_unitary_to_power_of_two(U: ComplexArray, num_qubits: int = 4) -> ComplexArray:
    """Embed an N x N unitary into a 2^q x 2^q unitary as block diag(U, I)."""
    N = U.shape[0]
    M = 2 ** num_qubits
    if U.shape[0] != U.shape[1]:
        raise ValueError("U must be square")
    if N > M:
        raise ValueError(f"Cannot embed dimension {N} into {M}")
    out = np.eye(M, dtype=np.complex128)
    out[:N, :N] = U
    return out


def halmos_block_encoding(A: ComplexArray, beta: Optional[float] = None) -> Tuple[ComplexArray, float]:
    """Return a unitary Halmos dilation W for A/beta.

    W = [[K, sqrt(I - K K^*)], [sqrt(I - K^* K), -K^*]], K=A/beta.
    The top-left block equals A/beta. Requires beta >= ||A||_2.
    """
    if A.shape[0] != A.shape[1]:
        raise ValueError("Halmos dilation implemented for square matrices")
    if beta is None:
        beta = float(np.linalg.norm(A, ord=2))
    if beta <= 0:
        raise ValueError("beta must be positive")
    K = A / beta
    n = A.shape[0]
    I = np.eye(n, dtype=np.complex128)
    left_defect = sqrt_hermitian(I - K @ K.conj().T, eps=0.0)
    right_defect = sqrt_hermitian(I - K.conj().T @ K, eps=0.0)
    top = np.hstack([K, left_defect])
    bottom = np.hstack([right_defect, -K.conj().T])
    W = np.vstack([top, bottom]).astype(np.complex128)
    return W, beta


def build_fmt_povm(F: ComplexArray) -> Tuple[List[ComplexArray], float, float]:
    """Build the canonical POVM associated with the FMT analysis frame.

    Formally, if the j-th FMT row defines a frame ket |f_j>, the canonical
    POVM is E_j = A^{-1/2}|f_j><f_j|A^{-1/2}, A=sum_j |f_j><f_j|=F^*F.
    Because the canonical N=10 FMT is highly ill-conditioned in double precision,
    this routine computes the equivalent canonical tight frame using the polar
    factor U = F(F^*F)^(-1/2), evaluated robustly by SVD. The effects are the
    row projectors of U and satisfy sum_j E_j = I up to numerical precision.
    """
    U = polar_unitarization(F)
    effects: List[ComplexArray] = []
    min_eig = float("inf")
    for j in range(U.shape[0]):
        ket = np.conjugate(U[j, :]).reshape(-1, 1)
        E = (ket @ ket.conj().T).astype(np.complex128)
        E = (E + E.conj().T) / 2.0
        effects.append(E)
        eigs = np.linalg.eigvalsh(E)
        min_eig = min(min_eig, float(np.min(eigs)))
    completeness = sum(effects, np.zeros_like(effects[0]))
    err = float(np.linalg.norm(completeness - np.eye(F.shape[1]), ord="fro"))
    return effects, err, min_eig



def coherent_reduction(F: ComplexArray, r: int = 5) -> Dict[str, object]:
    """Coherent rank-one reduction of the polar FMT frame (paper Section 10).

    Implements, in the native C^2 (x) V_r sheet-outer ordering of the FMT
    output y = (LOW_0..LOW_{r-1}, HIGH_0..HIGH_{r-1})^T:

      * p_Omega  : the unique rank-one D_r-invariant coherent projector
                   on V_r, p_Omega = |Omega><Omega|, |Omega>=(1/sqrt r) sum_k |k>.
      * R_chi    : the coisometric readout (I_2 (x) <Omega|) U_phi : C^{2r} -> C^2.
      * trace identities (Corollary 10.3) for the polar-conjugated lifts
        A_hat = U* (A (x) I_r) U,  B_hat = U* (B (x) p_Omega) U.

    Returns a dict of constructed operators and numerical residuals
    (coisometry defect, projector idempotency, and the three HS trace
    identities), all expected at the 1e-12..1e-15 level.
    """
    N = F.shape[0]
    if N != 2 * r:
        raise ValueError(f"coherent_reduction expects N=2r; got N={N}, r={r}")

    U = polar_unitarization(F)  # U_phi in U(2r)

    # Coherent line on V_r and its rank-one projector
    omega = np.ones(r, dtype=np.complex128) / math.sqrt(r)
    p_omega = np.outer(omega, omega.conj())  # r x r

    I2 = np.eye(2, dtype=np.complex128)
    Ir = np.eye(r, dtype=np.complex128)

    # D_r invariance check on V_r: rotation R and reflection S
    R = np.zeros((r, r), dtype=np.complex128)
    for k in range(r):
        R[(k + 1) % r, k] = 1.0
    S = np.zeros((r, r), dtype=np.complex128)
    for k in range(r):
        S[(-k) % r, k] = 1.0
    inv_R = float(np.linalg.norm(R @ p_omega @ R.conj().T - p_omega, ord="fro"))
    inv_S = float(np.linalg.norm(S @ p_omega @ S.conj().T - p_omega, ord="fro"))
    idem = float(np.linalg.norm(p_omega @ p_omega - p_omega, ord="fro"))
    herm = float(np.linalg.norm(p_omega - p_omega.conj().T, ord="fro"))

    # Coisometric readout R_chi = (I_2 (x) <Omega|) U   (sheet-outer ordering)
    bra = omega.conj().reshape(1, r)            # <Omega| : 1 x r
    I2_bra = np.kron(I2, bra)                    # 2 x 2r
    R_chi = I2_bra @ U                           # 2 x 2r
    coiso_defect = float(
        np.linalg.norm(R_chi @ R_chi.conj().T - I2, ord="fro")
    )
    # initial-subspace projector R_chi^* R_chi vs U^*(I_2 (x) p_Omega)U
    P_init = R_chi.conj().T @ R_chi
    P_ref = U.conj().T @ np.kron(I2, p_omega) @ U
    init_defect = float(np.linalg.norm(P_init - P_ref, ord="fro"))
    init_rank = int(round(float(np.real(np.trace(P_init)))))

    # Trace identities (Corollary 10.3): use Pauli set for B
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    A = I2 / math.sqrt(2.0)                       # tr(A^dag A) = 1
    B_list = [sx / 2.0, sy / 2.0, sz / 2.0]       # sum tr = 3/2

    def lift_A(M):
        return U.conj().T @ np.kron(M, Ir) @ U
    def lift_B(M):
        return U.conj().T @ np.kron(M, p_omega) @ U

    A_hat = lift_A(A)
    normA = float(np.real(np.trace(A_hat.conj().T @ A_hat)))   # expect 5*1=5
    res_A = abs(normA - r * float(np.real(np.trace(A.conj().T @ A))))

    res_B = 0.0
    sumB = 0.0
    for B in B_list:
        B_hat = lift_B(B)
        nB = float(np.real(np.trace(B_hat.conj().T @ B_hat)))  # expect tr(B^dag B)
        sumB += nB
        res_B = max(res_B, abs(nB - float(np.real(np.trace(B.conj().T @ B)))))

    # cross term <A_hat, B_hat> = tr(A^dag B) (=0 here since tr(I*sigma)=0)
    res_cross = 0.0
    for B in B_list:
        cross = complex(np.trace(A_hat.conj().T @ lift_B(B)))
        ref = complex(np.trace(A.conj().T @ B))
        res_cross = max(res_cross, abs(cross - ref))

    return {
        "p_omega": p_omega,
        "R_chi": R_chi,
        "U_phi": U,
        "residuals": {
            "projector_idempotency": idem,
            "projector_hermiticity": herm,
            "Dr_invariance_rotation": inv_R,
            "Dr_invariance_reflection": inv_S,
            "coisometry_defect": coiso_defect,
            "initial_projector_defect": init_defect,
            "initial_projector_rank": init_rank,
            "trace_identity_A_residual": res_A,
            "trace_identity_B_residual": res_B,
            "trace_identity_cross_residual": res_cross,
        },
        "values": {
            "norm_A_hat": normA,        # ~5
            "sum_norm_B_hat": sumB,     # ~3/2
            "ratio_A_to_B": normA / sumB if sumB else float("inf"),  # ~10/3
        },
    }


def normalize_signal(x: ComplexArray) -> ComplexArray:
    norm = np.linalg.norm(x)
    if norm == 0:
        raise ValueError("Cannot normalize zero signal")
    return (x / norm).astype(np.complex128)


def harmonic_signal(N: int = 10, frequency: int = 2) -> ComplexArray:
    n = np.arange(N)
    return normalize_signal(np.sin(2 * np.pi * frequency * n / N).astype(np.complex128))


def log_periodic_signal(N: int = 10, r: int = 5, omega: float = 3.0, phi: Optional[float] = None) -> ComplexArray:
    if phi is None:
        phi = golden_ratio()
    x = build_golden_lattice(N, r, phi)
    y = np.cos(omega * np.log(x)) + 0.25 * np.sin(2 * omega * np.log(x))
    return normalize_signal(y.astype(np.complex128))


def golden_pulse_signal(N: int = 10, pulse_indices: Iterable[int] = (0, 2, 5, 8)) -> ComplexArray:
    y = np.zeros(N, dtype=np.complex128)
    for idx in pulse_indices:
        if 0 <= idx < N:
            y[idx] = 1.0
    return normalize_signal(y)


def fibonacci_word(length: int, symbols: Tuple[str, str] = ("A", "B")) -> str:
    """Generate a Fibonacci word at least as long as requested."""
    a, b = symbols
    w0, w1 = a, a + b
    while len(w1) < length:
        w0, w1 = w1, w1 + w0
    return w1[:length]


def _rx(theta: float) -> ComplexArray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def _rz(theta: float) -> ComplexArray:
    return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=np.complex128)


def fibonacci_driven_qubit_readout(
    N: int = 10,
    theta_A: float = 0.37 * np.pi,
    theta_B: float = 0.61 * np.pi,
    noise_std: float = 0.0,
    seed: int = 7,
) -> ComplexArray:
    """Toy stroboscopic readout from a single qubit under Fibonacci A/B drive.

    This is not a Dumitrescu experiment simulator. It is a minimal synthetic signal generator
    with Fibonacci-ordered noncommuting rotations, useful for DSP benchmarking.
    """
    rng = np.random.default_rng(seed)
    word = fibonacci_word(N)
    A = _rx(theta_A)
    B = _rz(theta_B)
    psi = np.array([1.0, 0.0], dtype=np.complex128)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    readout = []
    for letter in word:
        U = A if letter == "A" else B
        psi = U @ psi
        val = np.real(np.vdot(psi, Z @ psi))
        if noise_std > 0:
            val += rng.normal(0.0, noise_std)
        readout.append(val)
    return normalize_signal(np.asarray(readout, dtype=np.complex128))


def energy_distribution(y: ComplexArray) -> RealArray:
    e = np.abs(y) ** 2
    total = float(np.sum(e))
    if total <= 0:
        return np.zeros_like(e, dtype=np.float64)
    return np.asarray(e / total, dtype=np.float64)


def spectral_entropy_from_energy(e: RealArray, eps: float = 1e-15) -> float:
    p = e[e > eps]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log(p)) / np.log(len(e)))


def gini_from_energy(e: RealArray) -> float:
    """Gini coefficient for nonnegative vector e."""
    x = np.sort(np.asarray(e, dtype=float))
    n = len(x)
    if n == 0 or np.sum(x) == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1) / n)


def spectrum_metrics(name: str, transform: str, coeffs: ComplexArray, recon_error: Optional[float]) -> SpectrumMetrics:
    e = energy_distribution(coeffs)
    es = np.sort(e)[::-1]
    return SpectrumMetrics(
        name=name,
        transform=transform,
        top1_energy_fraction=float(es[0]),
        top3_energy_fraction=float(np.sum(es[:3])),
        spectral_entropy=spectral_entropy_from_energy(e),
        gini=gini_from_energy(e),
        reconstruction_error=None if recon_error is None else float(recon_error),
    )


def compare_transforms(signals: Dict[str, ComplexArray], F: ComplexArray, D: ComplexArray) -> List[SpectrumMetrics]:
    metrics: List[SpectrumMetrics] = []
    F_inv = np.linalg.inv(F)
    D_inv = D.conj().T
    for name, x in signals.items():
        y_fmt = F @ x
        y_dft = D @ x
        err_fmt = np.linalg.norm(F_inv @ y_fmt - x) / np.linalg.norm(x)
        err_dft = np.linalg.norm(D_inv @ y_dft - x) / np.linalg.norm(x)
        metrics.append(spectrum_metrics(name, "FMT", y_fmt, err_fmt))
        metrics.append(spectrum_metrics(name, "DFT", y_dft, err_dft))
    return metrics


def fibonacci_braid_edge_signal(N: int = 10, seed: int = 11, noise_std: float = 0.0) -> ComplexArray:
    """Toy edge-qubit readout generated by Fibonacci-anyon braid matrices.

    This is a minimal topological proxy, not a full Dumitrescu/BdG simulator.
    It evolves a two-dimensional Fibonacci fusion state under a Fibonacci word
    in the two braid generators sigma_1 and sigma_2, then records a complex
    edge amplitude.  It is designed for the Artin-phase diagnostic.
    """
    rng = np.random.default_rng(seed)
    phi = golden_ratio()
    sigma1 = np.diag([np.exp(-4j * np.pi / 5), np.exp(3j * np.pi / 5)]).astype(np.complex128)
    Ffib = np.array([[phi ** -1, phi ** -0.5], [phi ** -0.5, -phi ** -1]], dtype=np.complex128)
    sigma2 = np.linalg.inv(Ffib) @ sigma1 @ Ffib
    psi = normalize_signal(np.array([1.0, phi ** -0.5], dtype=np.complex128))
    word = fibonacci_word(N)
    readout = []
    for letter in word:
        U = sigma1 if letter == "A" else sigma2
        psi = normalize_signal(U @ psi)
        val = psi[1] * np.conjugate(psi[0])
        if noise_std > 0:
            val += noise_std * (rng.normal() + 1j * rng.normal())
        readout.append(val)
    return normalize_signal(np.asarray(readout, dtype=np.complex128))


def commuting_trivial_edge_signal(N: int = 10, seed: int = 13, noise_std: float = 0.0) -> ComplexArray:
    """Toy trivial readout generated by commuting diagonal rotations.

    This is a control signal for the Artin-phase diagnostic: the A/B operations
    commute and therefore do not generate the non-Abelian phase structure of
    the Fibonacci braid proxy.
    """
    rng = np.random.default_rng(seed)
    A = np.diag([np.exp(-0.37j * np.pi), np.exp(0.37j * np.pi)]).astype(np.complex128)
    B = np.diag([np.exp(-0.61j * np.pi), np.exp(0.61j * np.pi)]).astype(np.complex128)
    psi = normalize_signal(np.array([1.0, 1.0], dtype=np.complex128))
    word = fibonacci_word(N)
    readout = []
    for letter in word:
        U = A if letter == "A" else B
        psi = normalize_signal(U @ psi)
        val = psi[1] * np.conjugate(psi[0])
        if noise_std > 0:
            val += noise_std * (rng.normal() + 1j * rng.normal())
        readout.append(val)
    return normalize_signal(np.asarray(readout, dtype=np.complex128))


def artin_phase(coeffs: ComplexArray, eps: float = 1e-12) -> RealArray:
    """Return Delta phi_j = unwrap(arg(y_{j+1}/y_j)).

    Pairs with near-zero adjacent coefficients are regularized only to avoid
    numerical division by zero.  The diagnostic is most meaningful when the
    transform coefficients have non-negligible adjacent magnitudes.
    """
    y0 = np.asarray(coeffs[:-1], dtype=np.complex128)
    y1 = np.asarray(coeffs[1:], dtype=np.complex128)
    safe = np.where(np.abs(y0) > eps, y0, eps + 0j)
    raw = np.angle(y1 / safe)
    return np.unwrap(raw).astype(np.float64)


def golden_artin_target(N: int = 10, r: int = 5, phi: Optional[float] = None) -> RealArray:
    """Target Artin phase progression phi^((j-r)/r), j=0,...,N-2."""
    if phi is None:
        phi = golden_ratio()
    j = np.arange(N - 1, dtype=float)
    return np.asarray(phi ** ((j - r) / r), dtype=np.float64)


def _linear_fit_metrics(x: RealArray, y: RealArray) -> Tuple[float, float, float, float, RealArray]:
    """Fit y ~= slope*x + intercept and return R^2, corr, slope, intercept, fitted."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 2:
        return 0.0, 0.0, 0.0, float(y[0]) if y.size else 0.0, np.zeros_like(y)
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
    return float(r2), corr, float(slope), float(intercept), fitted.astype(np.float64)


def artin_phase_metrics(name: str, transform: str, coeffs: ComplexArray, N: int = 10, r: int = 5, phi: Optional[float] = None) -> ArtinPhaseMetrics:
    dphi = artin_phase(coeffs)
    target = golden_artin_target(N=N, r=r, phi=phi)
    r2, corr, slope, intercept, fitted = _linear_fit_metrics(target, dphi)
    residual = dphi - fitted
    if dphi.size > 1:
        diffs = np.diff(dphi)
        net_sign = 1.0 if slope >= 0 else -1.0
        monotonicity = float(np.mean(net_sign * diffs >= -1e-12))
        total_variation = float(np.sum(np.abs(diffs)))
    else:
        monotonicity = 1.0
        total_variation = 0.0
    return ArtinPhaseMetrics(
        name=name,
        transform=transform,
        target_r2=float(r2),
        target_corr=float(corr),
        monotonicity_fraction=monotonicity,
        residual_rms=float(np.sqrt(np.mean(residual ** 2))) if residual.size else 0.0,
        phase_total_variation=total_variation,
        mean_abs_increment=float(np.mean(np.abs(dphi))) if dphi.size else 0.0,
        slope=float(slope),
        intercept=float(intercept),
        artin_phase=[float(v) for v in dphi],
        fitted_phase=[float(v) for v in fitted],
        target=[float(v) for v in target],
    )


def compare_artin_phases(signals: Dict[str, ComplexArray], F: ComplexArray, D: ComplexArray, N: int = 10, r: int = 5, phi: Optional[float] = None) -> List[ArtinPhaseMetrics]:
    """Compute Artin phase diagnostics for FMT and DFT coefficients."""
    out: List[ArtinPhaseMetrics] = []
    for name, x in signals.items():
        out.append(artin_phase_metrics(name, "FMT", F @ x, N=N, r=r, phi=phi))
        out.append(artin_phase_metrics(name, "DFT", D @ x, N=N, r=r, phi=phi))
    return out


def load_signals_csv(path: Path, N: int = 10) -> Dict[str, ComplexArray]:
    """Load optional user-provided real/complex signals from a CSV file.

    The first row is interpreted as column names. Each column must contain N
    samples. Complex values can be written in Python notation, e.g. 0.1+0.2j.
    This hook is meant for importing external BdG / edge-qubit readout data
    without changing the simulator.
    """
    import csv

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if len(rows) < N:
        raise ValueError(f"CSV contains {len(rows)} rows, expected at least {N}")
    signals: Dict[str, ComplexArray] = {}
    for field in reader.fieldnames or []:
        vals = []
        for row in rows[:N]:
            txt = row[field].strip().replace("i", "j")
            vals.append(complex(txt))
        signals[field] = normalize_signal(np.asarray(vals, dtype=np.complex128))
    return signals


def make_figures(outdir: Path, F: ComplexArray, U: ComplexArray, metrics: List[SpectrumMetrics], artin_metrics: Optional[List[ArtinPhaseMetrics]] = None, N: int = 10, r: int = 5) -> None:
    if plt is None:
        return
    outdir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Gram eigenvalues and singular values.
    sF = np.linalg.svd(F, compute_uv=False)
    gram_eigs = np.linalg.eigvalsh((F.conj().T @ F + F.T @ F.conjugate()) / 2.0)
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    ax.plot(np.arange(N), sF, marker="o", label="singular values of F_phi")
    ax.plot(np.arange(N), gram_eigs, marker="s", label="eigenvalues of F_phi^* F_phi")
    ax.set_xlabel("index")
    ax.set_ylabel("value")
    ax.set_title("FMT conditioning diagnostics")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "qfmt_matrix_diagnostics.png", dpi=180)
    plt.close(fig)

    # Figure 2: unitarity defect of F vs U.
    defects = [
        np.linalg.norm(F.conj().T @ F - np.eye(N), ord="fro"),
        np.linalg.norm(U.conj().T @ U - np.eye(N), ord="fro"),
    ]
    fig = plt.figure(figsize=(5.5, 4.0))
    ax = fig.add_subplot(111)
    ax.bar(["FMT F_phi", "QFMT U_phi"], defects)
    ax.set_ylabel("||A* A - I||_F")
    ax.set_title("Polar unitarization check")
    fig.tight_layout()
    fig.savefig(outdir / "qfmt_unitarity_defect.png", dpi=180)
    plt.close(fig)

    # Figure 3: benchmark metrics.
    names = sorted(set(m.name for m in metrics))
    transforms = ["FMT", "DFT"]
    width = 0.35
    xloc = np.arange(len(names))
    fig = plt.figure(figsize=(9.0, 4.5))
    ax = fig.add_subplot(111)
    for i, tr in enumerate(transforms):
        vals = [next(m.gini for m in metrics if m.name == nm and m.transform == tr) for nm in names]
        ax.bar(xloc + (i - 0.5) * width, vals, width, label=tr)
    ax.set_xticks(xloc)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Gini of spectral energy")
    ax.set_title("DFT vs FMT concentration benchmark")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "qfmt_benchmark_gini.png", dpi=180)
    plt.close(fig)

    # Figure 4: Artin phase diagnostic, if available.
    if artin_metrics:
        target = np.asarray(artin_metrics[0].target)
        fig = plt.figure(figsize=(8.5, 4.5))
        ax = fig.add_subplot(111)
        for m in artin_metrics:
            if m.transform == "FMT" and m.name in {"fib_braid_topological", "commuting_trivial"}:
                ax.plot(target, m.artin_phase, marker="o", label=f"{m.name} ({m.transform})")
        ax.set_xlabel("golden target progression")
        ax.set_ylabel("Artin phase increment")
        ax.set_title("FMT Artin phase diagnostic")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / "qfmt_artin_phase_diagnostic.png", dpi=180)
        plt.close(fig)

        names = [f"{m.name}-{m.transform}" for m in artin_metrics]
        r2_vals = [m.target_r2 for m in artin_metrics]
        fig = plt.figure(figsize=(9.0, 4.5))
        ax = fig.add_subplot(111)
        ax.bar(np.arange(len(names)), r2_vals)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_ylabel("R^2 vs golden Artin target")
        ax.set_title("Artin phase target fit")
        fig.tight_layout()
        fig.savefig(outdir / "qfmt_artin_phase_r2.png", dpi=180)
        plt.close(fig)


def run_demo(outdir: Path, N: int = 10, r: int = 5, external_signals: Optional[Dict[str, ComplexArray]] = None) -> SimulatorSummary:
    phi = golden_ratio()
    F = build_fmt_matrix(N=N, r=r, phi=phi)
    D = build_dft_matrix(N=N)
    U = polar_unitarization(F)
    U16 = embed_unitary_to_power_of_two(U, num_qubits=4)
    effects, povm_err, povm_min_eig = build_fmt_povm(F)
    W, beta = halmos_block_encoding(F)
    block_err = float(np.linalg.norm(W.conj().T @ W - np.eye(W.shape[0]), ord="fro"))

    signals = {
        "harmonic": harmonic_signal(N=N, frequency=2),
        "log_periodic": log_periodic_signal(N=N, r=r, omega=3.0, phi=phi),
        "golden_pulses": golden_pulse_signal(N=N),
        "fib_qubit_readout": fibonacci_driven_qubit_readout(N=N),
    }
    artin_signals = {
        "fib_braid_topological": fibonacci_braid_edge_signal(N=N),
        "commuting_trivial": commuting_trivial_edge_signal(N=N),
    }
    if external_signals:
        artin_signals.update(external_signals)

    metrics = compare_transforms(signals, F, D)
    artin_metrics = compare_artin_phases(artin_signals, F, D, N=N, r=r, phi=phi)

    summary = SimulatorSummary(
        phi=phi,
        N=N,
        r=r,
        fmt_diagnostics=matrix_diagnostics(F, "FMT F_phi"),
        qfmt_diagnostics=matrix_diagnostics(U, "polar QFMT U_phi"),
        embedded_qfmt_diagnostics=matrix_diagnostics(U16, "4-qubit embedded QFMT"),
        povm_completeness_error=povm_err,
        povm_min_effect_eigenvalue=povm_min_eig,
        block_encoding_unitarity_error=block_err,
        block_encoding_scale_beta=beta,
        benchmark_metrics=metrics,
        artin_phase_metrics=artin_metrics,
    )

    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "qfmt_summary.json", "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)

    # Coherent rank-one reduction (paper Section 10): operators and residuals.
    cr = coherent_reduction(F, r=r)
    with open(outdir / "qfmt_coherent_reduction.json", "w", encoding="utf-8") as f:
        json.dump({"residuals": cr["residuals"], "values": cr["values"]}, f, indent=2)

    # Save matrices for inspection.
    np.savez(
        outdir / "qfmt_matrices.npz",
        F_phi=F,
        U_phi=U,
        U_phi_embedded_16=U16,
        dft=D,
        gram=F.conj().T @ F,
        halmos_block_encoding=W,
        p_omega=cr["p_omega"],
        R_chi=cr["R_chi"],
    )
    with open(outdir / "qfmt_artin_phase_metrics.json", "w", encoding="utf-8") as f:
        json.dump([asdict(m) for m in artin_metrics], f, indent=2)
    make_figures(outdir, F, U, metrics, artin_metrics=artin_metrics, N=N, r=r)
    return summary


def print_summary(summary: SimulatorSummary) -> None:
    print("QFMT simulator summary")
    print("======================")
    print(f"phi = {summary.phi:.12f}, N = {summary.N}, r = {summary.r}")
    print("\nFMT diagnostics:")
    print(f"  cond(F_phi) = {summary.fmt_diagnostics.condition_number:.6g}")
    print(f"  ||F*F-I||_F = {summary.fmt_diagnostics.frobenius_unitarity_defect:.6g}")
    print(f"  singular values range = [{summary.fmt_diagnostics.min_singular_value:.6g}, {summary.fmt_diagnostics.max_singular_value:.6g}]")
    print("\nQFMT polar gate diagnostics:")
    print(f"  cond(U_phi) = {summary.qfmt_diagnostics.condition_number:.6g}")
    print(f"  ||U*U-I||_F = {summary.qfmt_diagnostics.frobenius_unitarity_defect:.6g}")
    print("\n4-qubit embedding:")
    print(f"  shape = {summary.embedded_qfmt_diagnostics.shape}")
    print(f"  ||U16*U16-I||_F = {summary.embedded_qfmt_diagnostics.frobenius_unitarity_defect:.6g}")
    print("\nPOVM / block encoding:")
    print(f"  POVM completeness ||sum E_j-I||_F = {summary.povm_completeness_error:.6g}")
    print(f"  min effect eigenvalue = {summary.povm_min_effect_eigenvalue:.6g}")
    print(f"  Halmos block encoding beta = {summary.block_encoding_scale_beta:.6g}")
    print(f"  Halmos unitarity error = {summary.block_encoding_unitarity_error:.6g}")
    print("\nBenchmarks:")
    for m in summary.benchmark_metrics:
        print(
            f"  {m.name:18s} {m.transform:3s} "
            f"top1={m.top1_energy_fraction:.3f} top3={m.top3_energy_fraction:.3f} "
            f"entropy={m.spectral_entropy:.3f} gini={m.gini:.3f} "
            f"recon={m.reconstruction_error:.2e}"
        )
    print("\nArtin phase diagnostics:")
    for m in summary.artin_phase_metrics:
        print(
            f"  {m.name:22s} {m.transform:3s} "
            f"R2={m.target_r2:.3f} corr={m.target_corr:.3f} "
            f"mono={m.monotonicity_fraction:.3f} rms={m.residual_rms:.3e}"
        )


def script_directory() -> Path:
    """Return the folder that contains this Python file.

    All default outputs are written relative to this folder, so if the user
    copies qfmt_simulator.py into a local project directory and runs it there,
    the folder <project>/qfmt_outputs is created automatically. No absolute
    /mnt/... path is hard-coded.
    """
    try:
        return Path(__file__).resolve().parent
    except NameError:  # interactive notebooks
        return Path.cwd().resolve()


def resolve_output_dir(outdir_arg: Optional[str]) -> Path:
    """Resolve the output folder.

    Default: <folder containing qfmt_simulator.py>/qfmt_outputs.
    If --outdir is supplied as a relative path, it is interpreted relative to
    the folder containing qfmt_simulator.py, not relative to the shell cwd.
    Absolute --outdir paths are honored explicitly.
    """
    base = script_directory()
    if outdir_arg is None or outdir_arg.strip() == "":
        return base / "qfmt_outputs"
    out = Path(outdir_arg).expanduser()
    if out.is_absolute():
        return out
    return base / out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fibonacci--Mellin / Quantum FMT simulator")
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory. Default: qfmt_outputs next to qfmt_simulator.py",
    )
    parser.add_argument("--N", type=int, default=10, help="Number of FMT nodes")
    parser.add_argument("--r", type=int, default=5, help="Rank/cell parameter; canonical N=2r")
    parser.add_argument(
        "--signals-csv",
        type=str,
        default=None,
        help="Optional CSV with N-sample external signals, e.g. BdG edge-qubit readouts",
    )
    args = parser.parse_args()

    outdir = resolve_output_dir(args.outdir)
    external = None
    if args.signals_csv:
        csv_path = Path(args.signals_csv).expanduser()
        if not csv_path.is_absolute():
            csv_path = script_directory() / csv_path
        external = load_signals_csv(csv_path, N=args.N)
    summary = run_demo(outdir, N=args.N, r=args.r, external_signals=external)
    print_summary(summary)
    print(f"\nSaved outputs in: {outdir.resolve()}")


if __name__ == "__main__":
    main()
