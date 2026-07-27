from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from numpy.typing import NDArray

from .constants import golden_ratio
from .signals import fibonacci_word, normalize

ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]


@dataclass(frozen=True)
class OperatorWitness:
    commutator_fro: float
    order_difference_mean: float
    order_difference_std: float

    def to_dict(self) -> dict:
        return asdict(self)


def fibonacci_braid_generators() -> tuple[ComplexArray, ComplexArray]:
    phi = golden_ratio()
    sigma1 = np.diag([np.exp(-4j * np.pi / 5), np.exp(3j * np.pi / 5)]).astype(np.complex128)
    f_matrix = np.array([[phi**-1, phi**-0.5], [phi**-0.5, -phi**-1]], dtype=np.complex128)
    sigma2 = np.linalg.inv(f_matrix) @ sigma1 @ f_matrix
    return sigma1, np.asarray(sigma2, dtype=np.complex128)


def commuting_generators() -> tuple[ComplexArray, ComplexArray]:
    a = np.diag([np.exp(-0.37j * np.pi), np.exp(0.37j * np.pi)]).astype(np.complex128)
    b = np.diag([np.exp(-0.61j * np.pi), np.exp(0.61j * np.pi)]).astype(np.complex128)
    return a, b


def operator_witness(a: ComplexArray, b: ComplexArray, samples: int = 256, seed: int = 1) -> OperatorWitness:
    rng = np.random.default_rng(seed)
    commutator = a @ b - b @ a
    differences = []
    for _ in range(samples):
        state = rng.normal(size=a.shape[0]) + 1j * rng.normal(size=a.shape[0])
        state = normalize(state.astype(np.complex128))
        differences.append(float(np.linalg.norm(a @ b @ state - b @ a @ state)))
    return OperatorWitness(
        commutator_fro=float(np.linalg.norm(commutator, ord="fro")),
        order_difference_mean=float(np.mean(differences)),
        order_difference_std=float(np.std(differences, ddof=1)),
    )


def edge_readout(a: ComplexArray, b: ComplexArray, n: int = 10, seed: int = 0, noise_std: float = 0.0) -> ComplexArray:
    rng = np.random.default_rng(seed)
    state = normalize((rng.normal(size=2) + 1j * rng.normal(size=2)).astype(np.complex128))
    values = []
    for letter in fibonacci_word(n):
        state = normalize((a if letter == "A" else b) @ state)
        value = state[1] * np.conjugate(state[0])
        if noise_std > 0:
            value += noise_std * (rng.normal() + 1j * rng.normal())
        values.append(value)
    return normalize(np.asarray(values, dtype=np.complex128))


def artin_phase(coefficients: ComplexArray, eps: float = 1e-12) -> RealArray:
    y0 = np.asarray(coefficients[:-1], dtype=np.complex128)
    y1 = np.asarray(coefficients[1:], dtype=np.complex128)
    safe = np.where(np.abs(y0) > eps, y0, eps + 0j)
    return np.unwrap(np.angle(y1 / safe)).astype(np.float64)


def phase_features(coefficients: ComplexArray) -> NDArray[np.float64]:
    """Features designed to distinguish ordered noncommuting and commuting controls.

    They are exploratory statistics, not topological invariants.
    """
    phase = artin_phase(coefficients)
    if phase.size < 3:
        curvature = np.zeros(1)
    else:
        curvature = np.diff(phase, n=2)
    energy = np.abs(coefficients) ** 2
    energy = energy / max(float(np.sum(energy)), np.finfo(float).tiny)
    entropy = -float(np.sum(energy[energy > 0] * np.log(energy[energy > 0]))) / np.log(len(energy))
    return np.asarray(
        [
            float(np.mean(np.abs(phase))),
            float(np.std(phase)),
            float(np.sum(np.abs(np.diff(phase)))) if phase.size > 1 else 0.0,
            float(np.mean(np.abs(curvature))),
            float(np.std(curvature)),
            float(np.max(energy)),
            entropy,
        ],
        dtype=np.float64,
    )


def generate_classification_dataset(transform: ComplexArray, samples_per_class: int = 500, n: int = 10, noise_std: float = 0.02, seed: int = 17) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    rng = np.random.default_rng(seed)
    braid = fibonacci_braid_generators()
    commuting = commuting_generators()
    features: list[NDArray[np.float64]] = []
    labels: list[int] = []
    for label, pair in [(1, braid), (0, commuting)]:
        for _ in range(samples_per_class):
            local_seed = int(rng.integers(0, 2**31 - 1))
            signal = edge_readout(pair[0], pair[1], n=n, seed=local_seed, noise_std=noise_std)
            coeffs = transform @ signal
            features.append(phase_features(coeffs))
            labels.append(label)
    order = rng.permutation(len(labels))
    return np.asarray(features, dtype=np.float64)[order], np.asarray(labels, dtype=np.int64)[order]
