from qfmt.precision import high_precision_singular_spectrum


def test_high_precision_spectrum_is_positive():
    report = high_precision_singular_spectrum(n=4, r=2, decimal_digits=30)
    assert float(report.min_singular_value) > 0
    assert float(report.condition_number) >= 1
