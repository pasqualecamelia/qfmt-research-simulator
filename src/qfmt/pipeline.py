from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .benchmarks import concentration_monte_carlo, paired_transform_comparisons, topology_classification_benchmark
from .coherent import coherent_reduction
from .constants import golden_ratio
from .inverse import threshold_sweep
from .noise import quantum_noise_sweep
from .io import environment_report, git_revision, sha256_array, sha256_file, write_csv, write_json
from .plotting import concentration_plot, matrix_plots
from .polar import polar_diagnostics, polar_factor_svd
from .precision import certify_polar, precision_sweep
from .quantum import qiskit_synthesis_report, quantum_diagnostics
from .signals import log_periodic
from .topology import commuting_generators, fibonacci_braid_generators, operator_witness
from .transform import build_dft_matrix, build_fmt_matrix, matrix_diagnostics


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_pipeline(config_path: Path, output_dir: Path) -> dict[str, Any]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"

    n = int(config["model"]["N"])
    r = int(config["model"]["r"])
    fmt = build_fmt_matrix(n=n, r=r)
    dft = build_dft_matrix(n=n)
    unitary, positive, singular = polar_factor_svd(fmt)

    matrix_report = matrix_diagnostics(fmt, "F_phi").to_dict()
    polar_report = polar_diagnostics(fmt, unitary=unitary, positive=positive).to_dict()
    coherent_arrays, coherent_report_obj = coherent_reduction(fmt, r=r)
    quantum_arrays, quantum_report_obj = quantum_diagnostics(fmt, unitary, qubits=int(config["quantum"]["qubits"]))

    reference = log_periodic(n=n, r=r)
    data = fmt @ reference
    inverse_results = threshold_sweep(fmt, data, reference, config["inverse"]["rcond_values"])

    precision_records = precision_sweep(config["precision"]["decimal_digits"], n=n, r=r)
    polar_certification = certify_polar(
        n=n, r=r,
        decimal_digits=int(max(config["precision"]["decimal_digits"])),
    )

    mc = concentration_monte_carlo(
        fmt,
        dft,
        replicates=int(config["benchmarks"]["replicates"]),
        snr_values=tuple(float(v) for v in config["benchmarks"]["snr_db"]),
        seed=int(config["seed"]),
    )
    paired_comparisons = paired_transform_comparisons(
        mc,
        bootstrap_samples=int(config["benchmarks"]["bootstrap_samples"]),
        seed=int(config["seed"]),
    )
    topology_report_fmt = topology_classification_benchmark(
        fmt,
        samples_per_class=int(config["topology"]["samples_per_class"]),
        noise_std=float(config["topology"]["noise_std"]),
        folds=int(config["topology"]["folds"]),
        repeats=int(config["topology"]["repeats"]),
        permutations=int(config["topology"]["permutations"]),
        bootstrap_samples=int(config["topology"]["bootstrap_samples"]),
        seed=int(config["seed"]),
    )
    topology_report_dft = topology_classification_benchmark(
        dft,
        samples_per_class=int(config["topology"]["samples_per_class"]),
        noise_std=float(config["topology"]["noise_std"]),
        folds=int(config["topology"]["folds"]),
        repeats=int(config["topology"]["repeats"]),
        permutations=int(config["topology"]["permutations"]),
        bootstrap_samples=int(config["topology"]["bootstrap_samples"]),
        seed=int(config["seed"]),
    )
    noise_rows = quantum_noise_sweep(
        unitary,
        depolarizing_probabilities=config["noise"]["depolarizing_probabilities"],
        phase_standard_deviations=config["noise"]["phase_standard_deviations"],
        samples=int(config["noise"]["samples"]),
        seed=int(config["seed"]),
    )
    braid_witness = operator_witness(*fibonacci_braid_generators(), samples=512, seed=int(config["seed"]))
    commuting_witness = operator_witness(*commuting_generators(), samples=512, seed=int(config["seed"]))

    matrix_plots(fmt, unitary, figures_dir)
    concentration_plot(mc, figures_dir)

    arrays_path = output_dir / "qfmt_arrays.npz"
    np.savez(
        arrays_path,
        F_phi=fmt,
        DFT=dft,
        U_phi=unitary,
        H_phi=positive,
        singular_values=singular,
        p_omega=coherent_arrays["p_omega"],
        R_chi=coherent_arrays["R_chi"],
        initial_projector=coherent_arrays["initial_projector"],
        **quantum_arrays,
    )

    write_json(output_dir / "matrix_validation.json", matrix_report)
    write_json(output_dir / "polar_validation.json", polar_report)
    write_json(output_dir / "coherent_validation.json", coherent_report_obj.to_dict())
    write_json(output_dir / "quantum_validation.json", quantum_report_obj.to_dict())
    write_json(output_dir / "precision_report.json", [row.to_dict() for row in precision_records])
    write_json(output_dir / "polar_certification.json", polar_certification.to_dict())
    write_json(output_dir / "inverse_threshold_sweep.json", [row.to_dict() for row in inverse_results])
    write_json(output_dir / "topology_classification.json", {"FMT": topology_report_fmt.to_dict(), "DFT": topology_report_dft.to_dict()})
    write_json(
        output_dir / "operator_witnesses.json",
        {"fibonacci_braid": braid_witness.to_dict(), "commuting_control": commuting_witness.to_dict()},
    )
    write_csv(output_dir / "concentration_monte_carlo.csv", [row.to_dict() for row in mc])
    write_csv(output_dir / "concentration_comparison.csv", [row.to_dict() for row in paired_comparisons])
    write_csv(output_dir / "quantum_noise_sweep.csv", [row.to_dict() for row in noise_rows])
    write_json(output_dir / "environment.json", environment_report())

    qiskit_report = qiskit_synthesis_report(quantum_arrays["embedded_unitary"], optimization_level=int(config["quantum"]["optimization_level"])) if bool(config["quantum"]["try_qiskit"]) else {"available": False, "reason": "disabled by configuration"}
    write_json(output_dir / "qiskit_synthesis.json", qiskit_report)

    repo_root = config_path.resolve().parent.parent
    manifest = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "software_version": "0.1.0",
        "git_revision": git_revision(repo_root),
        "config": config,
        "config_sha256": sha256_file(config_path),
        "array_hashes": {
            "F_phi": sha256_array(fmt),
            "U_phi": sha256_array(unitary),
            "R_chi": sha256_array(coherent_arrays["R_chi"]),
        },
        "output_hashes": {"qfmt_arrays.npz": sha256_file(arrays_path)},
        "summary": {
            "phi": golden_ratio(),
            "N": n,
            "r": r,
            "fmt_condition_number_float64": matrix_report["condition_number"],
            "polar_reconstruction_relative_error": polar_report["reconstruction_frobenius_relative_error"],
            "coisometry_fro": coherent_report_obj.coisometry_fro,
            "halmos_unitarity_fro": quantum_report_obj.block_unitarity_fro,
            "topology_auc_fmt": topology_report_fmt.auc,
            "topology_auc_dft": topology_report_dft.auc,
            "topology_permutation_p_fmt": topology_report_fmt.permutation_p_value,
            "topology_permutation_p_dft": topology_report_dft.permutation_p_value,
        },
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest
