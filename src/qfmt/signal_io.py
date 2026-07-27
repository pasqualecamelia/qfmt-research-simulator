"""Real-signal input for analysis: CSV (last column = value) and WAV (stdlib)."""
from __future__ import annotations
import csv as _csv
import wave
import numpy as np
from numpy.typing import NDArray


def load_csv(path: str, column: int | None = None) -> NDArray[np.float64]:
    rows = []
    with open(path, newline="") as fh:
        for row in _csv.reader(fh):
            if not row:
                continue
            try:
                rows.append([float(v) for v in row])
            except ValueError:
                continue
    arr = np.array(rows, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    return arr[:, column] if column is not None else arr[:, -1]


def load_wav(path: str) -> tuple[NDArray[np.float64], int]:
    with wave.open(path, "rb") as wf:
        nch, sw, fr, nfr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(nfr)
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw)
    if dtype is None:
        raise ValueError(f"unsupported sample width {sw}")
    data = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data / (float(np.max(np.abs(data))) or 1.0), fr


def windows(signal: NDArray[np.float64], size: int, hop: int | None = None):
    hop = hop or size
    for start in range(0, max(len(signal) - size + 1, 0), hop):
        yield start, signal[start:start + size]
