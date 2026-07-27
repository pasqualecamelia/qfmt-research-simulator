#!/usr/bin/env python3
"""Convenience launcher for the quick reproducibility profile.

This launcher supports both execution modes:
1. installed package: ``python -m pip install -e .``;
2. direct execution from the repository root, without installation.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

# Allow the VS Code "Run Python File" button to work even when the editable
# package has not yet been installed in the selected Python environment.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qfmt.pipeline import run_pipeline  # noqa: E402


if __name__ == "__main__":
    output_dir = ROOT / "outputs" / "quick_local"
    manifest = run_pipeline(ROOT / "configs" / "quick.yaml", output_dir)
    print("QFMT quick profile completed.")
    print(f"Manifest: {output_dir / 'run_manifest.json'}")
    print(
        "FMT condition number (float64): "
        f"{manifest['summary']['fmt_condition_number_float64']:.6e}"
    )
