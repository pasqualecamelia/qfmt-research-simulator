import numpy as np

from qfmt.transform import build_dft_matrix, build_fmt_matrix, matrix_diagnostics


def test_fmt_shape_and_finiteness():
    matrix = build_fmt_matrix(n=10, r=5)
    assert matrix.shape == (10, 10)
    assert np.isfinite(matrix).all()


def test_dft_is_unitary():
    matrix = build_dft_matrix(10)
    assert np.linalg.norm(matrix.conj().T @ matrix - np.eye(10), ord="fro") < 1e-12


def test_fmt_diagnostics_report_ill_conditioning():
    report = matrix_diagnostics(build_fmt_matrix(), "FMT")
    assert report.condition_number > 1e10
    assert report.max_singular_value > report.min_singular_value
