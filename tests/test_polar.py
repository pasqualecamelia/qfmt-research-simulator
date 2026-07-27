from qfmt.polar import polar_diagnostics, polar_factor_svd
from qfmt.transform import build_fmt_matrix


def test_polar_factor_is_unitary_and_reconstructs():
    matrix = build_fmt_matrix()
    unitary, positive, _ = polar_factor_svd(matrix)
    report = polar_diagnostics(matrix, unitary, positive)
    assert report.unitary_frobenius_defect < 1e-12
    assert report.positive_hermiticity_defect < 1e-12
    assert report.reconstruction_frobenius_relative_error < 1e-12
