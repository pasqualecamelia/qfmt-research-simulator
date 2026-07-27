import numpy as np
import pytest
from qfmt import FMT

def test_selfcheck_matches_validated_residuals():
    out = FMT(10, 5, "phi").self_check()
    assert out["pass"] is True
    assert out["numerical_rank"] == 8
    assert out["condition_number"] > 1e15
    assert out["coherent_coisometry_defect"] < 1e-12

def test_parametric_base():
    f = FMT(12, 6, 3.0)
    assert abs(f.base - 3.0) < 1e-12 and f.matrix.shape == (12, 12)

def test_base_rejects_invalid():
    with pytest.raises(ValueError):
        FMT(10, 5, 0.5)

def test_scale_readout_gain_invariant():
    f = FMT(10, 5, "phi")
    s = np.random.default_rng(0).standard_normal(10)
    assert abs(f.scale_readout(s).high_low_ratio - f.scale_readout(9.1 * s).high_low_ratio) < 1e-9

def test_reconstruct_is_condition_aware():
    f = FMT(10, 5, "phi")
    s = np.random.default_rng(1).standard_normal(10).astype(complex)
    x_hat, rep = f.reconstruct(f.transform(s))
    assert rep.effective_rank <= 10 and rep.threshold > 0 and rep.residual_norm < 1.0

def test_coherent_requires_2r():
    FMT(10, 5).coherent_reduction()
    with pytest.raises(ValueError):
        FMT(12, 5).coherent_reduction()
