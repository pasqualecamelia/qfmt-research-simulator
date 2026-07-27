from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

from .pipeline import run_pipeline

SUBCMDS = {"run", "selfcheck", "analyze", "dashboard"}

def _add_params(p):
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--r", type=int, default=5)
    p.add_argument("--base", default="phi")

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qfmt", description="Reproducible FMT/QFMT research simulator")
    sub = ap.add_subparsers(dest="cmd")

    rp = sub.add_parser("run", help="full reproducibility pipeline (validated v0.1 workflow)")
    rp.add_argument("--config", type=Path, default=Path("configs/canonical.yaml"))
    rp.add_argument("--output", type=Path, default=Path("outputs/canonical"))

    sp = sub.add_parser("selfcheck", help="certify FMT identities on a chosen config"); _add_params(sp)
    an = sub.add_parser("analyze", help="gain-invariant scale readout of a CSV/WAV signal")
    _add_params(an); an.add_argument("signal"); an.add_argument("--column", type=int, default=None)
    db = sub.add_parser("dashboard", help="write the standalone in-browser comparison dashboard")
    db.add_argument("--out", default="QFMT_Dashboard.html")
    db.add_argument("--signals", default=None, help="folder of CSVs to preload")
    return ap

def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # back-compat: `qfmt --config ...` (no subcommand) -> behave as `qfmt run ...`
    if not argv or (argv[0] not in SUBCMDS and argv[0].startswith("-")):
        argv = ["run"] + argv
    args = build_parser().parse_args(argv)

    if args.cmd in (None, "run"):
        manifest = run_pipeline(args.config, args.output)
        s = manifest["summary"]
        print("QFMT pipeline completed")
        print(f"  output: {args.output.resolve()}")
        print(f"  cond(F_phi): {s['fmt_condition_number_float64']:.6e}")
        print(f"  polar residual: {s['polar_reconstruction_relative_error']:.3e}")
        print(f"  topology AUC FMT (exploratory): {s['topology_auc_fmt']:.3f}")
        print(f"  topology AUC DFT (control): {s['topology_auc_dft']:.3f}")
        return

    from .api import FMT
    if args.cmd == "selfcheck":
        print(json.dumps(FMT(args.n, args.r, args.base).self_check(), indent=2)); return

    if args.cmd == "analyze":
        from . import signal_io as sio
        sig = sio.load_wav(args.signal)[0] if args.signal.lower().endswith(".wav") else sio.load_csv(args.signal, args.column)
        f = FMT(args.n, args.r, args.base)
        if len(sig) < f.n:
            print(f"signal too short ({len(sig)}) for n={f.n}", file=sys.stderr); sys.exit(2)
        rds = [f.scale_readout(w).to_dict() for _, w in sio.windows(sig, f.n)]
        agg = {k: float(np.mean([d[k] for d in rds])) for k in ("high_low_ratio", "high_fraction", "log_balance")}
        print(json.dumps({"config": {"n": f.n, "r": f.r, "base": f.base},
                          "windows": len(rds), "mean": agg}, indent=2)); return

    if args.cmd == "dashboard":
        from .dashboard import write_dashboard
        out = write_dashboard(args.out, args.signals)
        print(f"dashboard written: {out}"); return

if __name__ == "__main__":
    main()
