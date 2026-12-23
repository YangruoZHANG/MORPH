"""Run the dimensionality-reduction and latent-space scripts from one entry point.

Examples
--------
List the available tasks:
    python algorithms/dimensionality_reduction/pipeline.py list

Run latent-axis screening and then compare 2-D projections:
    python algorithms/dimensionality_reduction/pipeline.py screen
    python algorithms/dimensionality_reduction/pipeline.py compare

Forward extra arguments to an implementation script:
    python algorithms/dimensionality_reduction/pipeline.py compare -- --coarse-nodes 24
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
ALGORITHMS_DIR = PROJECT_ROOT / "algorithms"


@dataclass(frozen=True)
class Task:
    script: str
    description: str
    accepts_project_root: bool = True

    @property
    def path(self) -> Path:
        return ALGORITHMS_DIR / self.script


TASKS = {
    "screen": Task(
        "make_spatial_latent_case_series.py",
        "Read four Xenium datasets; construct and screen embedding/PCA/NMF/"
        "signature axes; export selected latent cases.",
    ),
    "compare": Task(
        "compare_2d_trajectory_projections.py",
        "Compare coarse 2-D trajectory projections using the selected-case CSV.",
    ),
    "gse-slices": Task(
        "make_gse245582_latent_trajectory_slices.py",
        "Draw the GSE245582 latent-trajectory slice figure from precomputed NMF data.",
    ),
    "root-nmf": Task(
        "compute_root_specific_nmf_programs.py",
        "Compute root-specific NMF programs. Required input paths must be supplied.",
        accepts_project_root=False,
    ),
}


def print_tasks() -> None:
    print("Dimensionality-reduction tasks")
    for name, task in TASKS.items():
        print(f"  {name:10s} {task.description}")
        print(f"             {task.path}")
    print("\nRecommended order: screen -> compare")
    print("GSE slices and root-specific NMF are independent/special-purpose tasks.")


def strip_separator(extra: Sequence[str]) -> list[str]:
    values = list(extra)
    if values and values[0] == "--":
        values.pop(0)
    return values


def has_option(arguments: Sequence[str], option: str) -> bool:
    return option in arguments or any(arg.startswith(f"{option}=") for arg in arguments)


def build_command(task: Task, extra: Sequence[str]) -> list[str]:
    forwarded = strip_separator(extra)
    command = [sys.executable, str(task.path)]
    if task.accepts_project_root and not has_option(forwarded, "--project-root"):
        command.extend(["--project-root", str(PROJECT_ROOT)])
    command.extend(forwarded)
    return command


def run_task(name: str, extra: Sequence[str], dry_run: bool) -> None:
    task = TASKS[name]
    if not task.path.exists():
        raise FileNotFoundError(f"Implementation script not found: {task.path}")
    command = build_command(task, extra)
    print("[RUN] " + subprocess.list2cmdline(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified launcher for dimensionality-reduction scripts."
    )
    parser.add_argument(
        "task",
        choices=["list", "screen", "compare", "gse-slices", "root-nmf", "main"],
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command without running it.",
    )
    args, extra = parser.parse_known_args()

    if args.task == "list":
        print_tasks()
        return 0
    if args.task == "main":
        if extra:
            parser.error("'main' does not accept forwarded arguments")
        run_task("screen", [], args.dry_run)
        run_task("compare", [], args.dry_run)
        return 0
    run_task(args.task, extra, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

