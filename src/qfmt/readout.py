"""Gain-invariant scale readout (v0.2).

The FMT coefficients split at the unit frequency omega=1 (index r) into a LOW
sheet (omega<1) and a HIGH sheet (omega>1). Any ratio of the two sheet energies
is invariant under a global gain s -> c*s. This invariance is a property of the
ratio architecture, not evidence that this frame is superior to any other.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from numpy.typing import NDArray

CArr = NDArray[np.complex128]


@dataclass(frozen=True)
class ScaleReadout:
    r: int
    low_energy: float
    unit_energy: float
    high_energy: float
    high_low_ratio: float     # gain-invariant
    high_fraction: float      # high/(low+high), gain-invariant, in [0,1]
    log_balance: float        # log(high/low), gain-invariant

    def to_dict(self) -> dict:
        return asdict(self)


def scale_readout(coeffs: CArr, r: int) -> ScaleReadout:
    p = np.abs(np.asarray(coeffs, dtype=np.complex128).reshape(-1)) ** 2
    low = float(p[:r].sum())
    unit = float(p[r]) if r < len(p) else 0.0
    high = float(p[r + 1:].sum())
    tiny = np.finfo(float).tiny
    return ScaleReadout(r, low, unit, high,
                        high / max(low, tiny),
                        high / max(low + high, tiny),
                        float(np.log(max(high, tiny) / max(low, tiny))))
