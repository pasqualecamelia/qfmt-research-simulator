from qfmt.polar import polar_factor_svd
from qfmt.quantum import quantum_diagnostics
from qfmt.transform import build_fmt_matrix


def test_embedding_povm_and_halmos_are_certified():
    matrix = build_fmt_matrix()
    unitary, _, _ = polar_factor_svd(matrix)
    _, report = quantum_diagnostics(matrix, unitary, qubits=4)
    assert report.embedded_dimension == 16
    assert report.embedded_unitarity_fro < 1e-12
    assert report.povm_completeness_fro < 1e-12
    assert report.block_unitarity_fro < 1e-9
    assert report.block_recovery_fro < 1e-12
