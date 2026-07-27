from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class NoiseRecord:
    model: str
    strength: float
    mean_state_fidelity: float
    std_state_fidelity: float
    samples: int

    def to_dict(self) -> dict:
        return asdict(self)


def haar_state(dimension: int, rng: np.random.Generator) -> ComplexArray:
    vector = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    return np.asarray(vector / np.linalg.norm(vector), dtype=np.complex128)


def depolarizing_fidelity(dimension: int, probability: float) -> float:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must lie in [0,1]")
    return float((1.0 - probability) + probability / dimension)


def phase_jitter_fidelity(
    unitary: ComplexArray,
    standard_deviation: float,
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    if standard_deviation < 0:
        raise ValueError("standard_deviation must be nonnegative")
    rng = np.random.default_rng(seed)
    dimension = unitary.shape[0]
    fidelities = []
    for _ in range(samples):
        state = haar_state(dimension, rng)
        ideal = unitary @ state
        phases = rng.normal(0.0, standard_deviation, size=dimension)
        noisy = np.exp(1j * phases) * ideal
        # |<psi|phi>|^2 for unit vectors lies in [0,1] by Cauchy-Schwarz; the
        # clip removes floating-point excess (e.g. 1.0000000000000002 at
        # standard_deviation = 0), which is roundoff, not physics.
        fidelities.append(float(min(1.0, max(0.0, abs(np.vdot(ideal, noisy)) ** 2))))
    mean = float(min(1.0, max(0.0, float(np.mean(fidelities)))))
    return mean, float(np.std(fidelities, ddof=1))


def quantum_noise_sweep(
    unitary: ComplexArray,
    depolarizing_probabilities: Iterable[float] = (0.0, 0.001, 0.01, 0.05, 0.1),
    phase_standard_deviations: Iterable[float] = (0.0, 0.001, 0.01, 0.05, 0.1),
    samples: int = 1000,
    seed: int = 0,
) -> list[NoiseRecord]:
    dimension = unitary.shape[0]
    rows: list[NoiseRecord] = []
    for probability in depolarizing_probabilities:
        fidelity = depolarizing_fidelity(dimension, float(probability))
        rows.append(NoiseRecord("depolarizing", float(probability), fidelity, 0.0, samples))
    for index, standard_deviation in enumerate(phase_standard_deviations):
        mean, std = phase_jitter_fidelity(
            unitary,
            float(standard_deviation),
            samples=samples,
            seed=seed + index,
        )
        rows.append(NoiseRecord("phase_jitter", float(standard_deviation), mean, std, samples))
    return rows
