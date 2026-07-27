from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .signals import add_complex_noise, harmonic, linear_chirp, log_periodic, sparse_golden_pulses
from .topology import generate_classification_dataset

ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]


@dataclass(frozen=True)
class ConcentrationRecord:
    signal: str
    transform: str
    snr_db: float
    replicate: int
    top1: float
    top3: float
    entropy: float
    gini: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ClassificationReport:
    auc: float
    auc_ci_low: float
    auc_ci_high: float
    permutation_p_value: float
    permutations: int
    bootstrap_samples: int
    samples: int
    features: int

    def to_dict(self) -> dict:
        return asdict(self)


def energy_distribution(coefficients: ComplexArray) -> RealArray:
    energy = np.abs(coefficients) ** 2
    return np.asarray(energy / max(float(np.sum(energy)), np.finfo(float).tiny), dtype=np.float64)


def gini(values: RealArray) -> float:
    x = np.sort(np.asarray(values, dtype=float))
    if x.size == 0 or float(np.sum(x)) == 0:
        return 0.0
    n = x.size
    index = np.arange(1, n + 1)
    return float(2 * np.sum(index * x) / (n * np.sum(x)) - (n + 1) / n)


def concentration_metrics(coefficients: ComplexArray) -> tuple[float, float, float, float]:
    energy = energy_distribution(coefficients)
    sorted_energy = np.sort(energy)[::-1]
    positive = energy[energy > 0]
    entropy = float(-np.sum(positive * np.log(positive)) / np.log(len(energy)))
    return float(sorted_energy[0]), float(np.sum(sorted_energy[:3])), entropy, gini(energy)


def concentration_monte_carlo(fmt: ComplexArray, dft: ComplexArray, replicates: int = 100, snr_values: tuple[float, ...] = (40.0, 20.0, 10.0, 0.0), seed: int = 123) -> list[ConcentrationRecord]:
    n = fmt.shape[1]
    signals: dict[str, Callable[[], ComplexArray]] = {
        "harmonic": lambda: harmonic(n=n, frequency=2.0),
        "chirp": lambda: linear_chirp(n=n),
        "log_periodic": lambda: log_periodic(n=n, r=max(1, n // 2)),
        "golden_pulses": lambda: sparse_golden_pulses(n=n),
    }
    rng = np.random.default_rng(seed)
    rows: list[ConcentrationRecord] = []
    for snr in snr_values:
        for replicate in range(replicates):
            for name, factory in signals.items():
                noisy = add_complex_noise(factory(), snr_db=snr, rng=rng)
                for transform_name, transform in [("FMT", fmt), ("DFT", dft)]:
                    metrics = concentration_metrics(transform @ noisy)
                    rows.append(ConcentrationRecord(name, transform_name, snr, replicate, *metrics))
    return rows


def _bootstrap_auc(y: NDArray[np.int64], probability: RealArray, samples: int, rng: np.random.Generator) -> tuple[float, float]:
    aucs = []
    n = len(y)
    for _ in range(samples):
        index = rng.integers(0, n, size=n)
        if np.unique(y[index]).size < 2:
            continue
        aucs.append(roc_auc_score(y[index], probability[index]))
    if not aucs:
        return float("nan"), float("nan")
    return float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))


def _oof_probabilities(model: Pipeline, x: RealArray, y: NDArray[np.int64], folds: int, repeats: int, seed: int) -> RealArray:
    """Average repeated out-of-fold probabilities without leakage."""
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    total = np.zeros(len(y), dtype=np.float64)
    count = np.zeros(len(y), dtype=np.int64)
    for train, test in splitter.split(x, y):
        fitted = clone(model).fit(x[train], y[train])
        total[test] += fitted.predict_proba(x[test])[:, 1]
        count[test] += 1
    if np.any(count == 0):
        raise RuntimeError("cross-validation did not produce predictions for every sample")
    return total / count


def topology_classification_benchmark(transform: ComplexArray, samples_per_class: int = 500, noise_std: float = 0.02, folds: int = 5, repeats: int = 5, permutations: int = 200, bootstrap_samples: int = 1000, seed: int = 7) -> ClassificationReport:
    x, y = generate_classification_dataset(transform, samples_per_class=samples_per_class, n=transform.shape[1], noise_std=noise_std, seed=seed)
    model = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(max_iter=2000, random_state=seed))])
    probability = _oof_probabilities(model, x, y, folds=folds, repeats=repeats, seed=seed)
    auc = float(roc_auc_score(y, probability))
    rng = np.random.default_rng(seed)
    low, high = _bootstrap_auc(y, probability, bootstrap_samples, rng)
    permuted = []
    for index in range(permutations):
        y_perm = rng.permutation(y)
        p_perm = _oof_probabilities(model, x, y_perm, folds=folds, repeats=repeats, seed=seed + index + 1)
        permuted.append(float(roc_auc_score(y_perm, p_perm)))
    p_value = float((1 + np.sum(np.asarray(permuted) >= auc)) / (permutations + 1))
    return ClassificationReport(
        auc=auc,
        auc_ci_low=low,
        auc_ci_high=high,
        permutation_p_value=p_value,
        permutations=permutations,
        bootstrap_samples=bootstrap_samples,
        samples=int(len(y)),
        features=int(x.shape[1]),
    )



@dataclass(frozen=True)
class PairedTransformComparison:
    signal: str
    snr_db: float
    metric: str
    mean_fmt_minus_dft: float
    ci_low: float
    ci_high: float
    cohen_dz: float
    wilcoxon_p_value: float
    pairs: int

    def to_dict(self) -> dict:
        return asdict(self)


def paired_transform_comparisons(
    records: list[ConcentrationRecord],
    bootstrap_samples: int = 2000,
    seed: int = 0,
) -> list[PairedTransformComparison]:
    """Paired FMT-minus-DFT Gini comparison with bootstrap CI and Wilcoxon test."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    lookup: dict[tuple[str, float, int, str], ConcentrationRecord] = {
        (row.signal, row.snr_db, row.replicate, row.transform): row for row in records
    }
    groups = sorted({(row.signal, row.snr_db) for row in records})
    out: list[PairedTransformComparison] = []
    for signal_name, snr_db in groups:
        replicates = sorted({row.replicate for row in records if row.signal == signal_name and row.snr_db == snr_db})
        diff = np.asarray(
            [
                lookup[(signal_name, snr_db, replicate, "FMT")].gini
                - lookup[(signal_name, snr_db, replicate, "DFT")].gini
                for replicate in replicates
            ],
            dtype=np.float64,
        )
        boot = []
        for _ in range(bootstrap_samples):
            index = rng.integers(0, len(diff), size=len(diff))
            boot.append(float(np.mean(diff[index])))
        standard_deviation = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        dz = float(np.mean(diff) / standard_deviation) if standard_deviation > 0 else float("nan")
        try:
            p_value = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_value = 1.0
        out.append(
            PairedTransformComparison(
                signal=signal_name,
                snr_db=float(snr_db),
                metric="spectral_energy_gini",
                mean_fmt_minus_dft=float(np.mean(diff)),
                ci_low=float(np.quantile(boot, 0.025)),
                ci_high=float(np.quantile(boot, 0.975)),
                cohen_dz=dz,
                wilcoxon_p_value=p_value,
                pairs=len(diff),
            )
        )
    return out
