#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Safely retry GSE Truth-First V3.2 annotation.

Reason:
h5py-backed AnnData requires fancy row indices to be strictly increasing.
The GSE raw-cell indices requested by the cell-to-metacell mapping are not
necessarily monotonic.

This wrapper loads h5ad files into memory for GSE only. It does not change:
- the frozen tree;
- metacell mapping;
- marker programs;
- annotation thresholds;
- bootstrap settings;
- biological decision rules.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        default=".",
    )

    parser.add_argument(
        "--tree-root",
        default="outputs/tme_v7_4_3_3_anchor_bridge_all7",
    )

    parser.add_argument(
        "--freeze-dir",
        default="outputs/tme_v7_4_3_3_final_freeze",
    )

    parser.add_argument(
        "--output-root",
        default=(
            "outputs/"
            "truth_first_annotation_v3_2_on_tme_v7_4_3_3"
        ),
    )

    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=50,
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project = Path(args.project_root).resolve()
    label_dir = project / "algorithm" / "标签"

    if not label_dir.exists():
        raise FileNotFoundError(
            f"Missing annotation directory: {label_dir}"
        )

    original_runner_path = (
        label_dir
        / "run_truth_first_annotation_v3_2_on_v7_4_3_3.py"
    )

    if not original_runner_path.exists():
        raise FileNotFoundError(
            f"Missing original frozen annotation runner: "
            f"{original_runner_path}"
        )

    sys.path.insert(0, str(label_dir))

    import anndata as ad

    original_read_h5ad = ad.read_h5ad
    original_signature = inspect.signature(original_read_h5ad)

    def read_h5ad_in_memory(
        filename,
        *read_args,
        **read_kwargs,
    ):
        """
        Preserve all read_h5ad arguments while overriding backed=None.
        """

        try:
            bound = original_signature.bind_partial(
                filename,
                *read_args,
                **read_kwargs,
            )
            requested_backed = bound.arguments.get(
                "backed",
                None,
            )
            bound.arguments["backed"] = None

            print(
                "[GSE SAFE H5AD] loading into memory: "
                f"{filename} "
                f"(requested backed={requested_backed!r})",
                flush=True,
            )

            return original_read_h5ad(
                *bound.args,
                **bound.kwargs,
            )

        except TypeError:
            # Compatibility fallback for different anndata versions.
            kwargs = dict(read_kwargs)
            requested_backed = kwargs.pop(
                "backed",
                None,
            )

            print(
                "[GSE SAFE H5AD] loading into memory: "
                f"{filename} "
                f"(requested backed={requested_backed!r})",
                flush=True,
            )

            return original_read_h5ad(
                filename,
                *read_args,
                backed=None,
                **kwargs,
            )

    # Patch before importing the existing runner.
    ad.read_h5ad = read_h5ad_in_memory

    runner = importlib.import_module(
        "run_truth_first_annotation_v3_2_on_v7_4_3_3"
    )

    # Patch possible module aliases retained by the annotation engine.
    patched_modules = []

    for module_obj in (
        getattr(runner.engine, "ad", None),
        getattr(runner.engine, "anndata", None),
        getattr(runner.engine, "sc", None),
    ):
        if module_obj is None:
            continue

        if not hasattr(module_obj, "read_h5ad"):
            continue

        patched_modules.append(module_obj)
        module_obj.read_h5ad = read_h5ad_in_memory

    # ---------------------------------------------------------
    # Stage 1: retry GSE only
    # ---------------------------------------------------------

    sys.argv = [
        "run_truth_first_annotation_v3_2_on_v7_4_3_3.py",
        "--project-root",
        str(project),
        "--tree-root",
        args.tree_root,
        "--freeze-dir",
        args.freeze_dir,
        "--output-root",
        args.output_root,
        "--datasets",
        "GSE",
        "--bootstrap-n",
        str(args.bootstrap_n),
        "--force",
    ]

    print(
        "\n[STAGE 1] Retrying GSE with in-memory h5ad access.",
        flush=True,
    )

    gse_return_code = int(runner.main())

    if gse_return_code != 0:
        print(
            "[FINAL] GSE_SAFE_RETRY_FAILED",
            flush=True,
        )
        return gse_return_code

    # Restore standard read_h5ad behavior.
    ad.read_h5ad = original_read_h5ad

    for module_obj in patched_modules:
        module_obj.read_h5ad = original_read_h5ad

    # ---------------------------------------------------------
    # Stage 2: rebuild the complete four-dataset master reports
    # ---------------------------------------------------------

    sys.argv = [
        "run_truth_first_annotation_v3_2_on_v7_4_3_3.py",
        "--project-root",
        str(project),
        "--tree-root",
        args.tree_root,
        "--freeze-dir",
        args.freeze_dir,
        "--output-root",
        args.output_root,
        "--datasets",
        "GSE",
        "xenium_lung",
        "xenium_melanoma",
        "xenium_pancreatic",
        "--bootstrap-n",
        str(args.bootstrap_n),
    ]

    print(
        "\n[STAGE 2] Rebuilding the complete master annotation report.",
        flush=True,
    )

    master_return_code = int(runner.main())

    if master_return_code == 0:
        print(
            "[FINAL] "
            "GSE_SAFE_RETRY_AND_MASTER_REBUILD_PASS",
            flush=True,
        )

    return master_return_code


if __name__ == "__main__":
    raise SystemExit(main())