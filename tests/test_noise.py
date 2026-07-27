from qfmt.noise import depolarizing_fidelity, quantum_noise_sweep
from qfmt.polar import polar_factor_svd
from qfmt.transform import build_fmt_matrix


def test_depolarizing_fidelity_endpoints():
    assert depolarizing_fidelity(16, 0.0) == 1.0
    assert depolarizing_fidelity(16, 1.0) == 1.0 / 16.0


def test_noise_sweep_runs():
    unitary, _, _ = polar_factor_svd(build_fmt_matrix())
    rows = quantum_noise_sweep(unitary, depolarizing_probabilities=(0.0, 0.1), phase_standard_deviations=(0.0, 0.1), samples=10, seed=1)
    assert len(rows) == 4
    assert all(0.0 <= row.mean_state_fidelity <= 1.0 for row in rows)
