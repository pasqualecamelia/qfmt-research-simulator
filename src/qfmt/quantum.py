from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class QuantumDiagnostics:
    embedded_dimension: int
    embedded_unitarity_fro: float
    povm_completeness_fro: float
    povm_min_eigenvalue: float
    block_unitarity_fro: float
    block_recovery_fro: float
    beta: float
    postselection_lower_bound: float

    def to_dict(self) -> dict:
        return asdict(self)


def _sqrt_psd(matrix: ComplexArray, clipping_tolerance: float = 1e-12) -> ComplexArray:
    hermitian = (matrix + matrix.conj().T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    if float(np.min(eigenvalues)) < -clipping_tolerance:
        raise ValueError("matrix is not positive semidefinite within tolerance")
    safe = np.maximum(eigenvalues, 0.0)
    return np.asarray(eigenvectors @ np.diag(np.sqrt(safe)) @ eigenvectors.conj().T, dtype=np.complex128)


def embed_unitary(unitary: ComplexArray, qubits: int = 4) -> ComplexArray:
    n = unitary.shape[0]
    dimension = 2**qubits
    if unitary.shape[0] != unitary.shape[1]:
        raise ValueError("unitary must be square")
    if n > dimension:
        raise ValueError("unitary does not fit in requested qubit register")
    out = np.eye(dimension, dtype=np.complex128)
    out[:n, :n] = unitary
    return out


def canonical_povm_from_unitary(unitary: ComplexArray) -> tuple[list[ComplexArray], float, float]:
    effects: list[ComplexArray] = []
    min_eigenvalue = float("inf")
    for row in unitary:
        ket = np.conjugate(row).reshape(-1, 1)
        effect = ket @ ket.conj().T
        effect = (effect + effect.conj().T) / 2.0
        effects.append(effect)
        min_eigenvalue = min(min_eigenvalue, float(np.min(np.linalg.eigvalsh(effect))))
    completeness = sum(effects, np.zeros_like(effects[0]))
    error = float(np.linalg.norm(completeness - np.eye(unitary.shape[1]), ord="fro"))
    return effects, error, min_eigenvalue


def halmos_dilation(matrix: ComplexArray, beta: Optional[float] = None) -> tuple[ComplexArray, float, float]:
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Halmos dilation requires a square matrix")
    norm = float(np.linalg.norm(matrix, ord=2))
    scale = norm if beta is None else float(beta)
    if scale <= 0 or scale + 1e-14 < norm:
        raise ValueError("beta must satisfy beta >= ||A||_2")
    contraction = matrix / scale
    identity = np.eye(matrix.shape[0], dtype=np.complex128)
    left = _sqrt_psd(identity - contraction @ contraction.conj().T)
    right = _sqrt_psd(identity - contraction.conj().T @ contraction)
    dilation = np.block([[contraction, left], [right, -contraction.conj().T]])
    block_error = float(np.linalg.norm(dilation[: matrix.shape[0], : matrix.shape[1]] - contraction, ord="fro"))
    return np.asarray(dilation, dtype=np.complex128), scale, block_error


def quantum_diagnostics(matrix: ComplexArray, unitary: ComplexArray, qubits: int = 4) -> tuple[dict[str, ComplexArray], QuantumDiagnostics]:
    embedded = embed_unitary(unitary, qubits=qubits)
    effects, povm_error, povm_min = canonical_povm_from_unitary(unitary)
    block, beta, block_recovery = halmos_dilation(matrix)
    embedded_identity = np.eye(embedded.shape[0], dtype=np.complex128)
    block_identity = np.eye(block.shape[0], dtype=np.complex128)
    # Worst-case success probability for the top-left block is bounded by σ_min(A/β)^2.
    singular_values = np.linalg.svd(matrix / beta, compute_uv=False)
    lower_bound = float(singular_values[-1] ** 2)
    diagnostics = QuantumDiagnostics(
        embedded_dimension=int(embedded.shape[0]),
        embedded_unitarity_fro=float(np.linalg.norm(embedded.conj().T @ embedded - embedded_identity, ord="fro")),
        povm_completeness_fro=povm_error,
        povm_min_eigenvalue=povm_min,
        block_unitarity_fro=float(np.linalg.norm(block.conj().T @ block - block_identity, ord="fro")),
        block_recovery_fro=block_recovery,
        beta=beta,
        postselection_lower_bound=lower_bound,
    )
    arrays = {"embedded_unitary": embedded, "halmos_dilation": block}
    for index, effect in enumerate(effects):
        arrays[f"povm_{index}"] = effect
    return arrays, diagnostics


def qiskit_synthesis_report(unitary: ComplexArray, optimization_level: int = 3) -> dict:
    """Optionally synthesize/transpile a unitary with Qiskit.

    The function is isolated so the core package remains usable without Qiskit.
    """
    try:
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit.library import UnitaryGate
    except Exception as exc:  # pragma: no cover - optional dependency
        return {"available": False, "reason": str(exc)}
    dimension = unitary.shape[0]
    qubits = int(np.log2(dimension))
    if 2**qubits != dimension:
        raise ValueError("Qiskit synthesis requires a power-of-two unitary")
    circuit = QuantumCircuit(qubits)
    circuit.append(UnitaryGate(unitary), range(qubits))
    transpiled = transpile(circuit, basis_gates=["rz", "sx", "x", "cx"], optimization_level=optimization_level)
    return {
        "available": True,
        "qubits": qubits,
        "depth": int(transpiled.depth()),
        "size": int(transpiled.size()),
        "count_ops": {str(k): int(v) for k, v in transpiled.count_ops().items()},
    }
