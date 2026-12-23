#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast publication-label overlay for the soft-assignment overview (v2, self-contained loader).

This wrapper is deliberately self-contained for biological-label loading.  It
works even when the imported ``make_soft_assignment_visualization.py`` is an
older copy that does not contain ``load_publication_bio_labels``.

Label priority:
  1) CellMarker v6.3 ``display_label``
  2) CellMarker v6.2 ``display_label``
  3) CellMarker v6.1 ``display_label``
  4) v5 ``tme_detailed_label`` fallback
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

ALGORITHM_ROOT = Path(__file__).resolve().parents[1]
for p in [ALGORITHM_ROOT, ALGORITHM_ROOT / "建树", ALGORITHM_ROOT / "可视化", ALGORITHM_ROOT / "标签"]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import numpy as np
import pandas as pd

import make_soft_assignment_visualization as softviz


def _clean_label(value: Any) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "na"}:
        return ""
    return re.sub(r"\s+", " ", s)


def _empty_labels(n_nodes: int) -> pd.DataFrame:
    return pd.DataFrame({
        "node_id": np.arange(n_nodes, dtype=int),
        "bio_label": [""] * n_nodes,
        "annotation_mode": [""] * n_nodes,
        "detailed_confidence": [""] * n_nodes,
        "major_label": [""] * n_nodes,
        "bio_label_source": [""] * n_nodes,
    })


def _standardize_label_table(
    ann: pd.DataFrame,
    n_nodes: int,
    *,
    source_name: str,
    preferred_label_cols: list[str],
) -> pd.DataFrame:
    empty = _empty_labels(n_nodes)
    node_col = next(
        (c for c in ["node", "node_id", "metacell", "metacell_id"] if c in ann.columns),
        None,
    )
    label_col = next((c for c in preferred_label_cols if c in ann.columns), None)
    if node_col is None or label_col is None:
        return empty

    out = pd.DataFrame({
        "node_id": pd.to_numeric(ann[node_col], errors="coerce"),
        "bio_label": ann[label_col].map(_clean_label),
    })
    out["annotation_mode"] = (
        ann["annotation_mode"].map(_clean_label)
        if "annotation_mode" in ann.columns else ""
    )
    out["detailed_confidence"] = (
        ann["detailed_confidence"].map(_clean_label)
        if "detailed_confidence" in ann.columns else ""
    )
    if "major_label" in ann.columns:
        out["major_label"] = ann["major_label"].map(_clean_label)
    elif "tme_major_label" in ann.columns:
        out["major_label"] = ann["tme_major_label"].map(_clean_label)
    else:
        out["major_label"] = ""
    out["bio_label_source"] = source_name

    out = out.dropna(subset=["node_id"]).copy()
    out["node_id"] = out["node_id"].astype(int)
    out = out[(out["node_id"] >= 0) & (out["node_id"] < n_nodes)]
    out = out.drop_duplicates("node_id", keep="first")

    base = pd.DataFrame({"node_id": np.arange(n_nodes, dtype=int)})
    out = base.merge(out, on="node_id", how="left")
    for col in [
        "bio_label", "annotation_mode", "detailed_confidence",
        "major_label", "bio_label_source",
    ]:
        out[col] = out[col].fillna("").map(_clean_label)
    return out


def load_publication_labels_direct(
    project_root: Path,
    dataset: str,
    n_nodes: int,
) -> pd.DataFrame:
    candidates = [
        (
            project_root / "data" / "标签" /
            "trajectory_marker_cellmarker_detailed" / dataset /
            f"{dataset}_node_cellmarker_detailed_annotation_v6_3.csv",
            "CellMarker v6.3 display_label",
            ["display_label", "cellmarker_detailed_label", "v5_detailed_label", "major_label"],
        ),
        (
            project_root / "outputs" / "CB_figure" /
            "trajectory_marker_cellmarker_detailed_v6_2" / dataset /
            f"{dataset}_node_cellmarker_detailed_annotation_v6_2.csv",
            "CellMarker v6.2 display_label",
            ["display_label", "cellmarker_detailed_label", "v5_detailed_label", "major_label"],
        ),
        (
            project_root / "outputs" / "CB_figure" /
            "trajectory_marker_cellmarker_detailed_v6_1" / dataset /
            f"{dataset}_node_cellmarker_detailed_annotation_v6_1.csv",
            "CellMarker v6.1 display_label",
            ["display_label", "cellmarker_detailed_label", "v5_detailed_label", "major_label"],
        ),
        (
            project_root / "outputs" / "CB_figure" /
            "trajectory_marker_table_annotation_v5" / dataset /
            f"{dataset}_node_marker_annotation_v5.csv",
            "TME annotation v5 fallback",
            ["tme_detailed_label", "tme_major_label", "marker_label"],
        ),
    ]

    for path, source_name, label_cols in candidates:
        if not path.is_file():
            continue
        ann = pd.read_csv(path)
        labels = _standardize_label_table(
            ann,
            n_nodes,
            source_name=source_name,
            preferred_label_cols=label_cols,
        )
        n_labeled = int(labels["bio_label"].astype(str).str.strip().ne("").sum())
        if n_labeled > 0:
            print(f"[INFO] biological labels: {source_name} <- {path}", flush=True)
            return labels

    print(
        f"[WARN] no v6.3/v6.2/v6.1/v5 biological annotation found for {dataset}",
        flush=True,
    )
    return _empty_labels(n_nodes)


def run_one(
    project_root: Path,
    final_root: Path,
    dataset: str,
    out_root: Path,
    dpi: int,
    png_only: bool,
) -> Path:
    print(f"[INFO] softviz module: {Path(softviz.__file__).resolve()}", flush=True)
    print(
        "[INFO] core has load_publication_bio_labels: "
        f"{hasattr(softviz, 'load_publication_bio_labels')}",
        flush=True,
    )

    run_dir = softviz.run_dir_path(final_root, dataset)
    soft = pd.read_csv(run_dir / "soft_membership.csv")
    n_nodes = int(pd.to_numeric(soft["node_id"], errors="coerce").max()) + 1
    A, node_meta = softviz.build_wide_soft_membership(soft, n_nodes)
    roots_meta = softviz.load_roots_meta(run_dir, soft)
    diag = softviz.read_csv_if_exists(run_dir / "multi_root_membership_diagnostics.csv")
    if diag.empty:
        diag = softviz.compute_diag_from_A(A, node_meta, roots_meta, theta_A=0.30)
    else:
        diag = diag.sort_values("node_id").reset_index(drop=True)

    projection, meta_coords, cluster_colors = softviz.load_fast_dense_background_and_meta(
        project_root, dataset, "data/raw_cell_dense_embedding_bundle", n_nodes
    )
    projection = softviz.attach_cluster_colors(projection, cluster_colors)
    if meta_coords is None:
        raise RuntimeError(f"No cached dense UMAP coordinates found for {dataset}")

    outdir = softviz.ensure_dir(out_root / dataset)

    # Load v6.3 directly here.  This intentionally does not depend on the core
    # visualization file having any new loader function.
    node_labels = load_publication_labels_direct(project_root, dataset, n_nodes)
    label_sources = [
        str(x).strip()
        for x in node_labels["bio_label_source"].dropna().unique().tolist()
        if str(x).strip()
    ]
    label_source = label_sources[0] if label_sources else "none"
    n_labeled = int(node_labels["bio_label"].astype(str).str.strip().ne("").sum())
    print(f"[INFO] label source: {label_source}; labeled nodes={n_labeled}/{n_nodes}", flush=True)

    # Old core versions may still shorten labels such as Tumor/epithelial-like
    # to Tumor/epi.  Override that helper in-memory so the final detailed label
    # is preserved even when an older core script is imported.
    if hasattr(softviz, "short_tme_label"):
        softviz.short_tme_label = _clean_label

    display_name = softviz.DISPLAY_NAMES.get(dataset, dataset)
    softviz.save_overview_figure(
        outdir,
        dataset,
        display_name,
        projection,
        meta_coords,
        roots_meta,
        diag,
        A,
        dpi,
        node_labels=node_labels,
        add_biolabels=True,
        png_only=png_only,
    )

    pd.DataFrame([
        {
            "file": "soft_assignment_overview_v3_biolabel.png",
            "description": "Soft-assignment overview with evidence-gated publication biological labels.",
            "label_source": label_source,
            "n_labeled_nodes": n_labeled,
            "n_nodes": n_nodes,
            "softviz_module": str(Path(softviz.__file__).resolve()),
            "core_has_publication_loader": hasattr(softviz, "load_publication_bio_labels"),
        }
    ]).to_csv(
        outdir / "soft_assignment_biolabel_manifest_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return outdir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fast v6.3-aware publication biological labels on the soft-assignment overview (v2 self-contained loader)."
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("outputs/CB_figure/soft_assignment_v3_biolabel"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--png-only", action="store_true")
    args = parser.parse_args()

    outdir = run_one(
        args.project_root.resolve(),
        args.final_root.resolve(),
        args.dataset,
        args.out_root,
        args.dpi,
        args.png_only,
    )
    print(f"[DONE] {args.dataset}: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
