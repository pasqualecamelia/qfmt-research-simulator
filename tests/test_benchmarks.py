from qfmt.benchmarks import concentration_monte_carlo, paired_transform_comparisons, topology_classification_benchmark
from qfmt.transform import build_dft_matrix, build_fmt_matrix


def test_small_monte_carlo_runs():
    rows = concentration_monte_carlo(build_fmt_matrix(), build_dft_matrix(), replicates=2, snr_values=(20.0,), seed=1)
    assert len(rows) == 2 * 4 * 2
    assert all(0.0 <= row.top1 <= 1.0 for row in rows)
    comparisons = paired_transform_comparisons(rows, bootstrap_samples=10, seed=1)
    assert len(comparisons) == 4


def test_small_topology_benchmark_runs():
    report = topology_classification_benchmark(
        build_fmt_matrix(),
        samples_per_class=20,
        folds=2,
        repeats=1,
        permutations=2,
        bootstrap_samples=10,
        seed=2,
    )
    assert 0.0 <= report.auc <= 1.0
    assert 0.0 < report.permutation_p_value <= 1.0
