"""Report reusable dimensionality-reduction results and runtime caches."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1]


@dataclass(frozen=True)
class CacheItem:
    relative_path: str
    role: str


RESULTS = (
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "latent_axis_screening.csv",
        "full axis-screening table",
    ),
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "latent_axis_selected_cases.csv",
        "selected cases consumed by the 2-D comparison",
    ),
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "latent_axis_metacell_scores.csv",
        "metacell-level selected-axis scores",
    ),
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "latent_axis_best_by_space.csv",
        "best axis in each candidate space",
    ),
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "two_dimensional_projection_metrics.csv",
        "2-D projection metrics",
    ),
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "two_dimensional_projection_summary.csv",
        "2-D projection summary",
    ),
    CacheItem(
        "outputs/paper_figures/publication_submission_compact/"
        "GSE245582_T0_latent_state_assignments.csv",
        "GSE245582 latent-state assignments",
    ),
)


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def runtime_cache_summary(root: Path, relative: str) -> tuple[int, int]:
    directory = root / relative
    if not directory.exists():
        return 0, 0
    files = [path for path in directory.rglob("*") if path.is_file()]
    return len(files), sum(path.stat().st_size for path in files)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()
    root = Path(args.project_root).resolve()

    print(f"Project root: {root}")
    print("\nReusable result files")
    for item in RESULTS:
        path = root / item.relative_path
        if path.exists():
            stat = path.stat()
            modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"[OK]      {item.relative_path}\n"
                f"          {item.role}; {human_size(stat.st_size)}; {modified}"
            )
        else:
            print(f"[MISSING] {item.relative_path}\n          {item.role}")

    print("\nRuntime caches")
    for relative, role in (
        (".numba_cache", "Numba/UMAP compiled functions"),
        ("algorithms/__pycache__", "Python bytecode"),
    ):
        count, size = runtime_cache_summary(root, relative)
        state = "OK" if count else "MISSING"
        print(f"[{state}] {relative}: {count} files, {human_size(size)} ({role})")

    print(
        "\nImportant: these files are reusable outputs, not a transparent cache inside "
        "make_spatial_latent_case_series.py. Running the 'screen' task still reloads "
        "the four datasets and recomputes PCA/NMF/candidate axes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

