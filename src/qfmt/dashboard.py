"""Emit the standalone in-browser comparison dashboard.

By default copies the bundled dashboard (6 sample signals preloaded). With
--signals DIR it re-embeds every CSV in DIR as the initial dataset.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .signal_io import load_csv

_TEMPLATE = Path(__file__).resolve().parent.parent.parent / "interactive" / "QFMT_Dashboard.html"

def _samples_from_dir(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.glob("*.csv")):
        try:
            sig = load_csv(str(p))
            out[p.stem] = [round(float(v), 4) for v in sig]
        except Exception:
            pass
    return out

def write_dashboard(out_path: str, signals_dir: str | None = None) -> str:
    html = _TEMPLATE.read_text(encoding="utf-8")
    if signals_dir:
        samples = _samples_from_dir(Path(signals_dir))
        if samples:
            import re
            html = re.sub(r"const SAMPLE_SIGNALS=\{.*?\};",
                          "const SAMPLE_SIGNALS=" + json.dumps(samples) + ";",
                          html, count=1, flags=re.S)
    Path(out_path).write_text(html, encoding="utf-8")
    return out_path
