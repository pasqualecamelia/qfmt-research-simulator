from qfmt.coherent import coherent_reduction
from qfmt.transform import build_fmt_matrix


def test_coherent_reduction_identities():
    _, report = coherent_reduction(build_fmt_matrix(), r=5)
    assert report.projector_idempotency_fro < 1e-12
    assert report.dihedral_rotation_invariance_fro < 1e-12
    assert report.dihedral_reflection_invariance_fro < 1e-12
    assert report.coisometry_fro < 1e-12
    assert report.initial_projector_rank == 2
    assert report.trace_identity_a < 1e-12
    assert report.trace_identity_b < 1e-12
