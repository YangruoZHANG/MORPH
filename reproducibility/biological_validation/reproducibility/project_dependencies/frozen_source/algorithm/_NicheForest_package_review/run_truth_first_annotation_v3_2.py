#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run V3.2 audits and annotation for exactly three permitted datasets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from annotate_truth_first_multicompartment_v3_2 import BOOTSTRAP_N, DATASETS


def run(command: list[str], cwd: Path) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_2_multicompartment")
    parser.add_argument("--bootstrap-n", type=int, default=BOOTSTRAP_N)
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    scripts = Path(__file__).resolve().parent
    run([sys.executable, str(scripts / "audit_marker_availability_v3_2.py"), "--project-root", str(project), "--output-root", args.output_root], project)
    for dataset in DATASETS:
        run([sys.executable, str(scripts / "annotate_truth_first_multicompartment_v3_2.py"), "--project-root", str(project), "--dataset", dataset, "--output-root", args.output_root, "--bootstrap-n", str(args.bootstrap_n)], project)
    run([sys.executable, str(scripts / "summarize_truth_first_annotation_v3_2.py"), "--project-root", str(project), "--output-root", args.output_root], project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
