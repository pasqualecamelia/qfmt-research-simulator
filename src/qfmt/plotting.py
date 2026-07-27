from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .benchmarks import ConcentrationRecord


def matrix_plots(fmt: np.ndarray, unitary: np.ndarray, outdir: Path) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    singular = np.linalg.svd(fmt, compute_uv=False)
    squared = singular**2
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(np.arange(len(singular)), singular, marker="o", label="singular values of F")
    ax.semilogy(np.arange(len(squared)), squared, marker="s", label="squared singular values")
    ax.set_xlabel("index")
    ax.set_ylabel("magnitude")
    ax.set_title("FMT conditioning diagnostics")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = outdir / "fmt_conditioning.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    paths.append(path)

    defects = [np.linalg.norm(fmt.conj().T @ fmt - np.eye(fmt.shape[1]), ord="fro"), np.linalg.norm(unitary.conj().T @ unitary - np.eye(unitary.shape[1]), ord="fro")]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.bar(["FMT", "polar U"], defects)
    ax.set_yscale("log")
    ax.set_ylabel("Frobenius unitarity defect")
    ax.set_title("Polar unitarization")
    fig.tight_layout()
    path = outdir / "polar_unitarity.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    paths.append(path)
    return paths


def concentration_plot(records: list[ConcentrationRecord], outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, str, float], list[float]] = {}
    for row in records:
        groups.setdefault((row.signal, row.transform, row.snr_db), []).append(row.gini)
    snrs = sorted({row.snr_db for row in records}, reverse=True)
    signals = sorted({row.signal for row in records})
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(signals))
    width = 0.8 / (2 * len(snrs))
    offset = -(2 * len(snrs) - 1) * width / 2
    for snr in snrs:
        for transform in ["FMT", "DFT"]:
            values = [np.mean(groups[(signal, transform, snr)]) for signal in signals]
            ax.bar(x + offset, values, width, label=f"{transform}, {snr:g} dB")
            offset += width
    ax.set_xticks(x)
    ax.set_xticklabels(signals, rotation=20, ha="right")
    ax.set_ylabel("mean spectral-energy Gini")
    ax.set_title("Monte Carlo transform concentration")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    path = outdir / "concentration_monte_carlo.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
