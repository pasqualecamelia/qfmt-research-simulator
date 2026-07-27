from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.signal import chirp

from .constants import golden_ratio
from .lattice import golden_lattice

ComplexArray = NDArray[np.complex128]


def normalize(signal: ComplexArray) -> ComplexArray:
    x = np.asarray(signal, dtype=np.complex128)
    norm = float(np.linalg.norm(x))
    if norm == 0:
        raise ValueError("cannot normalize the zero signal")
    return np.asarray(x / norm, dtype=np.complex128)


def harmonic(n: int, frequency: float = 2.0, phase: float = 0.0) -> ComplexArray:
    index = np.arange(n, dtype=float)
    return normalize(np.exp(1j * (2 * np.pi * frequency * index / n + phase)))


def linear_chirp(n: int, f0: float = 0.5, f1: float = 4.0) -> ComplexArray:
    time = np.linspace(0.0, 1.0, n, endpoint=False)
    return normalize(chirp(time, f0=f0, f1=f1, t1=1.0, method="linear").astype(np.complex128))


def log_periodic(n: int, r: int = 5, omega: float = 3.0, phi: Optional[float] = None) -> ComplexArray:
    p = golden_ratio() if phi is None else float(phi)
    x = golden_lattice(n=n, r=r, phi=p)
    values = np.cos(omega * np.log(x)) + 0.25 * np.sin(2.0 * omega * np.log(x))
    return normalize(values.astype(np.complex128))


def sparse_golden_pulses(n: int, indices: Iterable[int] = (0, 2, 5, 8)) -> ComplexArray:
    values = np.zeros(n, dtype=np.complex128)
    for index in indices:
        if 0 <= index < n:
            values[index] = 1.0
    return normalize(values)


def fibonacci_word(length: int) -> str:
    if length <= 0:
        return ""
    a, b = "A", "AB"
    while len(b) < length:
        a, b = b, b + a
    return b[:length]


def colored_noise(n: int, exponent: float = 1.0, seed: int = 0) -> ComplexArray:
    rng = np.random.default_rng(seed)
    frequencies = np.fft.fftfreq(n)
    scale = np.ones(n, dtype=float)
    nonzero = np.abs(frequencies) > 0
    scale[nonzero] = np.abs(frequencies[nonzero]) ** (-exponent / 2.0)
    coeffs = (rng.normal(size=n) + 1j * rng.normal(size=n)) * scale
    return normalize(np.fft.ifft(coeffs).astype(np.complex128))


def add_complex_noise(signal: ComplexArray, snr_db: float, rng: np.random.Generator) -> ComplexArray:
    x = np.asarray(signal, dtype=np.complex128)
    power = float(np.mean(np.abs(x) ** 2))
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(noise_power / 2.0) * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
    return normalize(x + noise)
