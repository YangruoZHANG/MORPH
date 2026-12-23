#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all three current frozen NicheForest manuscript visualizations.")
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    scripts = [
        here / "make_figure1_current_results_legacy_style.py",
        here / "make_figure2_current_frozen_with_cmie.py",
        here / "make_synthetic_multiroot_validation_current.py",
        here.parent / "make_multitree_biological_interpretation_figure.py",
    ]
    for script in scripts:
        cmd = [sys.executable, str(script), "--package-root", str(args.package_root)]
        if args.output is not None:
            cmd += ["--output", str(args.output)]
        print("[RUN]", " ".join(cmd))
        subprocess.run(cmd, check=True)
    print("[DONE] all current frozen visualizations")


if __name__ == "__main__":
    main()
