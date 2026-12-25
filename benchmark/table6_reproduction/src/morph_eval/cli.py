from __future__ import annotations

import argparse
from pathlib import Path

from .evaluator import run


def main() -> None:
    here = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Score frozen trajectory predictions with six auditable metrics.")
    parser.add_argument("--source", type=Path, default=here, help="Self-contained Table 6 benchmark bundle")
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "results" / "recomputed_local",
        help="Output root; results are written in its results/ subdirectory",
    )
    args = parser.parse_args()
    provenance = run(args.source, args.output)
    print(f"Wrote {provenance['n_datasets']} datasets to {args.output / 'results'}")


if __name__ == "__main__":
    main()

