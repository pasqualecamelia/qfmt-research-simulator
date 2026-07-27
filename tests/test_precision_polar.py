from qfmt.precision import certify_polar
from qfmt.transform import build_fmt_matrix, matrix_diagnostics


def test_certified_spectrum_matches_multiprecision_values():
    cert = certify_polar(n=10, r=5, decimal_digits=50)
    assert abs(float(cert.sigma_min) - 6.70707500649e-19) < 1e-30
    assert abs(float(cert.sigma_max) - 3.1534107357327713) < 1e-12
    assert abs(float(cert.condition_number) / 4.70161841441e18 - 1.0) < 1e-9


def test_effective_rank_is_five_at_absolute_tolerance_1e6():
    cert = certify_polar(n=10, r=5, decimal_digits=50)
    ranks = cert.effective_rank_by_absolute_tolerance
    assert ranks["1e-06"] == 5
    assert ranks["1e-08"] == 6


def test_coherent_identities_hold_at_working_precision():
    cert = certify_polar(n=10, r=5, decimal_digits=50)
    assert float(cert.coisometry_defect_mp) < 1e-40
    assert float(cert.idempotency_defect_mp) < 1e-40


def test_double_precision_does_not_determine_the_polar_factor():
    """The point of the release: the identities survive, the factor does not."""
    cert = certify_polar(n=10, r=5, decimal_digits=50)
    # the coisometry identity holds in double precision as well ...
    assert cert.double_coisometry_defect < 1e-12
    # ... while the specific factor is off at O(1), and the bound explains it
    assert cert.double_polar_deviation_fro > 0.1
    assert cert.perturbation_bound > 1.0
    # on the retained rank-five block the two factors do agree
    assert cert.double_polar_deviation_on_retained_fro < 1e-6


def test_diagnostics_flag_double_precision_artefacts():
    report = matrix_diagnostics(build_fmt_matrix(), "F_phi")
    assert report.condition_number > 1e12
    assert "double-precision artefacts" in report.double_precision_note
