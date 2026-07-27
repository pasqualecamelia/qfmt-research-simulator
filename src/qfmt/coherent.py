from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from numpy.typing import NDArray

from .polar import polar_factor_svd

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class CoherentDiagnostics:
    projector_idempotency_fro: float
    projector_hermiticity_fro: float
    dihedral_rotation_invariance_fro: float
    dihedral_reflection_invariance_fro: float
    coisometry_fro: float
    initial_projector_fro: float
    initial_projector_rank: int
    trace_identity_a: float
    trace_identity_b: float
    trace_identity_cross: float
    norm_a_hat: float
    sum_norm_b_hat: float
    ratio_a_to_b: float

    def to_dict(self) -> dict:
        return asdict(self)


def coherent_projector(r: int) -> ComplexArray:
    if r <= 0:
        raise ValueError("r must be positive")
    omega = np.ones(r, dtype=np.complex128) / math.sqrt(r)
    return np.outer(omega, omega.conj())


def dihedral_generators(r: int) -> tuple[ComplexArray, ComplexArray]:
    rotation = np.zeros((r, r), dtype=np.complex128)
    reflection = np.zeros((r, r), dtype=np.complex128)
    for k in range(r):
        rotation[(k + 1) % r, k] = 1.0
        reflection[(-k) % r, k] = 1.0
    return rotation, reflection


def coherent_reduction(fmt_matrix: ComplexArray, r: int = 5) -> tuple[dict[str, ComplexArray], CoherentDiagnostics]:
    n = fmt_matrix.shape[0]
    if fmt_matrix.shape != (2 * r, 2 * r):
        raise ValueError(f"expected square N=2r matrix; got {fmt_matrix.shape}, r={r}")
    unitary, _, _ = polar_factor_svd(fmt_matrix)
    omega = np.ones(r, dtype=np.complex128) / math.sqrt(r)
    p_omega = np.outer(omega, omega.conj())
    identity2 = np.eye(2, dtype=np.complex128)
    identityr = np.eye(r, dtype=np.complex128)
    rotation, reflection = dihedral_generators(r)

    bra = omega.conj().reshape(1, r)
    readout = np.kron(identity2, bra) @ unitary
    initial = readout.conj().T @ readout
    initial_ref = unitary.conj().T @ np.kron(identity2, p_omega) @ unitary

    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    a = identity2 / math.sqrt(2.0)
    b_list = [sx / 2.0, sy / 2.0, sz / 2.0]

    def lift_a(value: ComplexArray) -> ComplexArray:
        return unitary.conj().T @ np.kron(value, identityr) @ unitary

    def lift_b(value: ComplexArray) -> ComplexArray:
        return unitary.conj().T @ np.kron(value, p_omega) @ unitary

    a_hat = lift_a(a)
    norm_a_hat = float(np.real(np.trace(a_hat.conj().T @ a_hat)))
    ref_a = r * float(np.real(np.trace(a.conj().T @ a)))
    trace_a = abs(norm_a_hat - ref_a)

    trace_b = 0.0
    cross = 0.0
    sum_b = 0.0
    for b in b_list:
        b_hat = lift_b(b)
        value = float(np.real(np.trace(b_hat.conj().T @ b_hat)))
        reference = float(np.real(np.trace(b.conj().T @ b)))
        sum_b += value
        trace_b = max(trace_b, abs(value - reference))
        cross = max(cross, abs(complex(np.trace(a_hat.conj().T @ b_hat)) - np.trace(a.conj().T @ b)))

    diagnostics = CoherentDiagnostics(
        projector_idempotency_fro=float(np.linalg.norm(p_omega @ p_omega - p_omega, ord="fro")),
        projector_hermiticity_fro=float(np.linalg.norm(p_omega - p_omega.conj().T, ord="fro")),
        dihedral_rotation_invariance_fro=float(np.linalg.norm(rotation @ p_omega @ rotation.conj().T - p_omega, ord="fro")),
        dihedral_reflection_invariance_fro=float(np.linalg.norm(reflection @ p_omega @ reflection.conj().T - p_omega, ord="fro")),
        coisometry_fro=float(np.linalg.norm(readout @ readout.conj().T - identity2, ord="fro")),
        initial_projector_fro=float(np.linalg.norm(initial - initial_ref, ord="fro")),
        initial_projector_rank=int(np.linalg.matrix_rank(initial, tol=1e-10)),
        trace_identity_a=float(trace_a),
        trace_identity_b=float(trace_b),
        trace_identity_cross=float(cross),
        norm_a_hat=norm_a_hat,
        sum_norm_b_hat=float(sum_b),
        ratio_a_to_b=float(norm_a_hat / sum_b),
    )
    operators = {
        "U_phi": unitary,
        "p_omega": p_omega,
        "R_chi": readout,
        "initial_projector": initial,
    }
    return operators, diagnostics
