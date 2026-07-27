from pathlib import Path

import yaml

from qfmt.pipeline import run_pipeline


def test_pipeline_end_to_end(tmp_path: Path):
    config = {
        "seed": 1,
        "model": {"N": 10, "r": 5},
        "inverse": {"rcond_values": [1e-10, 1e-12]},
        "precision": {"decimal_digits": [30]},
        "benchmarks": {"replicates": 1, "snr_db": [20], "bootstrap_samples": 5},
        "topology": {
            "samples_per_class": 12,
            "noise_std": 0.02,
            "folds": 2,
            "repeats": 1,
            "permutations": 1,
            "bootstrap_samples": 5,
        },
        "noise": {
            "depolarizing_probabilities": [0.0, 0.1],
            "phase_standard_deviations": [0.0, 0.1],
            "samples": 5,
        },
        "quantum": {"qubits": 4, "try_qiskit": False, "optimization_level": 1},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "output"
    manifest = run_pipeline(config_path, output)
    assert manifest["summary"]["N"] == 10
    assert (output / "run_manifest.json").exists()
    assert (output / "qfmt_arrays.npz").exists()
