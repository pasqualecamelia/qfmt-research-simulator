from qfmt.topology import commuting_generators, fibonacci_braid_generators, operator_witness


def test_noncommuting_witness_separates_operator_models():
    braid = operator_witness(*fibonacci_braid_generators(), samples=32, seed=1)
    control = operator_witness(*commuting_generators(), samples=32, seed=1)
    assert braid.commutator_fro > 1e-3
    assert control.commutator_fro < 1e-12
    assert braid.order_difference_mean > control.order_difference_mean
