from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .constants import golden_ratio

RealArray = NDArray[np.float64]


def golden_lattice(n: int = 10, r: int = 5, phi: Optional[float] = None) -> RealArray:
    """Return x_k = φ^(k/r), k=0,...,n-1."""
    if n <= 0 or r <= 0:
        raise ValueError("n and r must be positive")
    p = golden_ratio() if phi is None else float(phi)
    k = np.arange(n, dtype=np.float64)
    return np.asarray(p ** (k / r), dtype=np.float64)


def golden_frequencies(n: int = 10, r: int = 5, phi: Optional[float] = None) -> RealArray:
    """Return ω_j = φ^((j-r)/r), j=0,...,n-1."""
    if n <= 0 or r <= 0:
        raise ValueError("n and r must be positive")
    p = golden_ratio() if phi is None else float(phi)
    j = np.arange(n, dtype=np.float64)
    return np.asarray(p ** ((j - r) / r), dtype=np.float64)
