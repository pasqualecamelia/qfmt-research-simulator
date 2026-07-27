import numpy as np

from qfmt.inverse import svd_pseudoinverse
from qfmt.transform import build_fmt_matrix


def test_tsvd_is_stable_and_finite():
    matrix = build_fmt_matrix()
    pinv, rank = svd_pseudoinverse(matrix, rcond=1e-12)
    assert np.isfinite(pinv).all()
    assert 1 <= rank <= 10
    assert np.linalg.norm(matrix @ pinv @ matrix - matrix, ord="fro") < 1e-5
