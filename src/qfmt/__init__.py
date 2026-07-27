"""QFMT Research: reproducible Fibonacci--Mellin numerical experiments."""

from .constants import golden_ratio
from .transform import build_fmt_matrix, build_dft_matrix
from .polar import polar_factor_svd

__all__ = ["golden_ratio", "build_fmt_matrix", "build_dft_matrix", "polar_factor_svd"]
__version__ = "0.1.0"

# --- v0.2 parametric API (additive; underlying numerics unchanged) ---
from .api import FMT, resolve_base, ReconstructionReport  # noqa: E402,F401
from .readout import scale_readout, ScaleReadout          # noqa: E402,F401
__version__ = "0.3.0"
