from pathlib import Path

from qfmt.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
run_pipeline(ROOT / "configs" / "quick.yaml", ROOT / "outputs" / "quick")
