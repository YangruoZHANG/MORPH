#!/usr/bin/env python
"""Re-render frozen NicheForest stages 01-03 in the final selected embedding.

This module changes presentation coordinates only. Formal cell clusters,
cell-to-metacell assignments, exact roots, BASE_ONLY candidate edges, and
fixed-boundary Markov memberships are loaded without modification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
LEGACY_SOURCE = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_legacy_style_rebuild"
    / "scripts"
    / "source"
)
SELECTED_EMBEDDING = ROOT / "outputs" / "v7_8_1_frozen_A0_trajectory_aware_embedding"
SOURCE_ADAPTER = ROOT / "outputs" / "v7_8_1_frozen_visualization_adapter"
SELECTED_ADAPTER = ROOT / "outputs" / "v7_8_1_frozen_visualization_adapter_final_embedding"
OUTPUT_ROOT = (
    ROOT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hardlink_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, destination)


def hardlink_tree(source: Path, destination: Path, excluded_parts: set[str]) -> None:
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in excluded_parts for part in relative.parts):
            continue
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            hardlink_file(path, target)


def build_selected_adapter() -> None:
    if SELECTED_ADAPTER.exists():
        status = SELECTED_ADAPTER / "FINAL_EMBEDDING_ADAPTER_STATUS.json"
        if not status.exists():
            raise FileExistsError(f"Existing adapter has no status contract: {SELECTED_ADAPTER}")
        return
    SELECTED_ADAPTER.mkdir(parents=True)
    hardlink_tree(
        SOURCE_ADAPTER,
        SELECTED_ADAPTER,
        {"raw_cell_dense_embedding_bundle", "__pycache__"},
    )
    for dataset in DATASETS:
        selected = SELECTED_EMBEDDING / dataset / "raw_cell_dense_coordinates.csv.gz"
        if not selected.exists():
            raise FileNotFoundError(selected)
        for relative_root in (
            Path("raw_cell_dense_embedding_bundle"),
            Path("outputs") / "raw_cell_dense_embedding_bundle",
        ):
            hardlink_file(
                selected,
                SELECTED_ADAPTER
                / relative_root
                / dataset
                / "raw_cell_dense_coordinates.csv.gz",
            )
    status = {
        "status": "PASS",
        "visualization_only": True,
        "formal_tree_source": str(SOURCE_ADAPTER),
        "coordinate_source": str(SELECTED_EMBEDDING),
        "formal_objects_modified": False,
        "datasets": DATASETS,
    }
    (SELECTED_ADAPTER / "FINAL_EMBEDDING_ADAPTER_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_module(module: ModuleType, argv: list[str]) -> None:
    previous = sys.argv[:]
    try:
        sys.argv = [str(module.__file__), *argv]
        code = int(module.main())
    finally:
        sys.argv = previous
    if code != 0:
        raise RuntimeError(f"{module.__name__} returned {code}")


def patch_stage01(module: ModuleType) -> None:
    original = module.draw_umap_panel

    def draw_umap_panel(ax, data):
        original(ax, data)
        for text in ax.texts:
            if "legacy UMAP coordinates" in text.get_text():
                text.set_text(
                    "raw cells; frozen final trajectory-aware UMAP (display only)"
                )

    module.draw_umap_panel = draw_umap_panel


def patch_stage03(module: ModuleType) -> None:
    def load_current_formal_projection(project_root: Path, dataset: str, meta_names: list[str]):
        data_dir = (
            project_root
            / "NicheForest_v7_4_6_all7_reproduction_bundle"
            / "data"
            / dataset
        )
        current = pd.read_csv(data_dir / "cell_cluster_mapping.csv")
        mapping = (
            pd.read_csv(data_dir / "cell_to_metacell.csv")
            .sort_values("cell_index")
            .reset_index(drop=True)
        )
        dense_path = SELECTED_EMBEDDING / dataset / "raw_cell_dense_coordinates.csv.gz"
        dense = pd.read_csv(dense_path, usecols=["umap_1", "umap_2"])
        if len(current) != len(mapping) or len(current) != len(dense):
            raise ValueError(f"{dataset}: current cluster/mapping/final-embedding rows differ")
        cluster_names = sorted(
            current["cluster"].astype(str).unique(),
            key=lambda value: int("".join(ch for ch in value if ch.isdigit()) or 10**9),
        )
        cluster_to_int = {name: index for index, name in enumerate(cluster_names)}
        cell_labels = current["cluster"].astype(str).map(cluster_to_int).to_numpy(int)
        name_to_index = {str(name): index for index, name in enumerate(meta_names)}
        meta_index = (
            mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
        )
        valid = meta_index >= 0
        coords = dense[["umap_1", "umap_2"]].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(float)
        centroid = (
            pd.DataFrame(
                {
                    "meta_index": meta_index[valid],
                    "umap_1": coords[valid, 0],
                    "umap_2": coords[valid, 1],
                }
            )
            .groupby("meta_index")[["umap_1", "umap_2"]]
            .mean()
        )
        meta_coords = np.full((len(meta_names), 2), np.nan, dtype=float)
        meta_coords[centroid.index.to_numpy(int)] = centroid.to_numpy(float)
        if not np.isfinite(meta_coords).all():
            raise ValueError(f"{dataset}: final selected metacell coordinates are incomplete")
        palette = [module.plt.get_cmap("tab20")(index % 20) for index in range(len(cluster_names))]
        projection = {
            "coords": coords,
            "labels": cell_labels,
            "_cluster_colors": palette,
            "source": "frozen final trajectory-aware UMAP; formal clusters unchanged",
        }
        return projection, meta_coords, palette

    module.load_current_formal_projection = load_current_formal_projection


def patch_stage02(module: ModuleType) -> None:
    def dense_projection_for_clusters_v6(
        project_root: Path,
        dataset: str,
        data,
        coords2d: np.ndarray,
    ):
        data_dir = (
            project_root
            / "NicheForest_v7_4_6_all7_reproduction_bundle"
            / "data"
            / dataset
        )
        current = pd.read_csv(data_dir / "cell_cluster_mapping.csv")
        mapping = (
            pd.read_csv(data_dir / "cell_to_metacell.csv")
            .sort_values("cell_index")
            .reset_index(drop=True)
        )
        dense_path = SELECTED_EMBEDDING / dataset / "raw_cell_dense_coordinates.csv.gz"
        dense = pd.read_csv(dense_path, usecols=["umap_1", "umap_2"])
        if len(current) != len(mapping) or len(current) != len(dense):
            raise ValueError(f"{dataset}: current cluster/mapping/final-embedding rows differ")

        colors = module._cluster_colors_v6(data)
        cluster_names = sorted(
            current["cluster"].astype(str).unique(),
            key=lambda value: int("".join(ch for ch in value if ch.isdigit()) or 10**9),
        )
        if len(cluster_names) > len(colors):
            raise ValueError(f"{dataset}: formal cluster palette is incomplete")
        cluster_to_int = {name: index for index, name in enumerate(cluster_names)}
        labels = current["cluster"].astype(str).map(cluster_to_int).to_numpy(int)

        name_to_index = {str(name): index for index, name in enumerate(data.meta_names)}
        meta_index = (
            mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
        )
        coords = dense[["umap_1", "umap_2"]].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(float)
        finite = np.isfinite(coords).all(axis=1) & (meta_index >= 0)
        if finite.sum() < 50:
            raise ValueError(f"{dataset}: insufficient exact-mapped selected coordinates")

        centroid = (
            pd.DataFrame(
                {
                    "meta_index": meta_index[finite],
                    "umap_1": coords[finite, 0],
                    "umap_2": coords[finite, 1],
                }
            )
            .groupby("meta_index")[["umap_1", "umap_2"]]
            .median()
        )
        meta_coords = np.full((len(data.meta_names), 2), np.nan, dtype=float)
        meta_coords[centroid.index.to_numpy(int)] = centroid.to_numpy(float)
        if not np.isfinite(meta_coords).all():
            missing = int((~np.isfinite(meta_coords).all(axis=1)).sum())
            raise ValueError(f"{dataset}: {missing} formal metacells lack selected coordinates")
        return {
            "coords": coords[finite],
            "labels": labels[finite],
            "meta_coords": meta_coords,
            "label": "UMAP",
            "note": "frozen final trajectory-aware UMAP; exact cell-to-metacell projection",
        }

    module._dense_projection_for_clusters_v6 = dense_projection_for_clusters_v6


def selected_summary() -> dict[str, dict[str, str]]:
    frame = pd.read_csv(SELECTED_EMBEDDING / "ALL7_EMBEDDING_SELECTION_SUMMARY.csv")
    return {str(row["dataset"]): row.astype(str).to_dict() for _, row in frame.iterrows()}


def augment_stage02_metadata() -> None:
    summary = selected_summary()
    stage_root = OUTPUT_ROOT / "02_candidate_graph_publish_style_v15"
    for dataset in DATASETS:
        path = stage_root / dataset / "selected_config.csv"
        frame = pd.read_csv(path)
        frame["final_display_embedding_config"] = summary[dataset]["selected_config"]
        frame["display_coordinates_changed_vs_previous"] = summary[dataset]["coordinates_changed"]
        frame["display_coordinate_sha256"] = sha256(
            SELECTED_EMBEDDING / dataset / "raw_cell_dense_coordinates.csv.gz"
        )
        frame["display_metacell_projection"] = (
            "exact cell-to-metacell median aggregation in selected embedding"
        )
        frame["display_only_formal_graph_unchanged"] = True
        frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_coordinate_audit() -> None:
    summary = selected_summary()
    rows = []
    for dataset in DATASETS:
        source = SELECTED_EMBEDDING / dataset / "raw_cell_dense_coordinates.csv.gz"
        adapter_one = (
            SELECTED_ADAPTER
            / "raw_cell_dense_embedding_bundle"
            / dataset
            / "raw_cell_dense_coordinates.csv.gz"
        )
        adapter_two = (
            SELECTED_ADAPTER
            / "outputs"
            / "raw_cell_dense_embedding_bundle"
            / dataset
            / "raw_cell_dense_coordinates.csv.gz"
        )
        source_hash = sha256(source)
        if sha256(adapter_one) != source_hash or sha256(adapter_two) != source_hash:
            raise RuntimeError(f"{dataset}: adapter coordinate hash mismatch")
        rows.append(
            {
                "dataset": dataset,
                "selected_config": summary[dataset]["selected_config"],
                "coordinates_changed_vs_previous": summary[dataset]["coordinates_changed"],
                "stage01_coordinate_source": str(source),
                "stage02_coordinate_source": str(adapter_two),
                "stage02_metacell_projection_method": "exact cell-to-metacell median aggregation in selected embedding",
                "stage03_coordinate_source": str(source),
                "selected_coordinate_sha256": source_hash,
                "formal_clusters_modified": False,
                "candidate_edges_modified": False,
                "soft_membership_modified": False,
                "frozen_A0_modified": False,
            }
        )
    output = OUTPUT_ROOT / "FINAL_EMBEDDING_STAGES_01_03_COORDINATE_AUDIT.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_figure_contract() -> None:
    contract = """# Final-embedding early-stage figure contract

Core conclusion: all seven datasets use the same frozen final selected embedding from clustering through direction visualization, while formal analytical objects remain unchanged.

Figure archetype: image plate + structural overlays.

Target/output: publication-ready PNG plus editable PDF/SVG where supported.

Backend: Python/matplotlib only.

Panel map:
- Stage 01: formal clusters in spatial coordinates and final selected expression-space embedding.
- Stage 02: frozen BASE_ONLY candidate graphs in spatial and final selected embedding coordinates.
- Stage 03: fixed-boundary Markov soft membership in the same final selected embedding.

Evidence hierarchy:
- Hero evidence: coordinate identity across stages, audited by SHA256.
- Validation evidence: unchanged cluster, candidate-edge, membership, root and A0 inputs.
- Controls: GSE193460 retains current_display because it won the predeclared embedding selection.

Reviewer risk: the final embedding is a visualization layer selected without biological labels. It must not be presented as an independent validation of topology or biology.
"""
    (OUTPUT_ROOT / "FINAL_EMBEDDING_STAGES_01_03_FIGURE_CONTRACT.md").write_text(
        contract, encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-render frozen stages 01-03 using the final selected embedding."
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--stages",
        default="01,02,03",
        help="Comma-separated early stages to render: 01,02,03.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    requested = {item.strip() for item in args.stages.split(",") if item.strip()}
    if not requested or not requested.issubset({"01", "02", "03"}):
        raise ValueError(f"Invalid --stages value: {args.stages}")
    if not SELECTED_EMBEDDING.exists():
        raise FileNotFoundError(SELECTED_EMBEDDING)
    stage_outputs = {
        "01": "01_all_datasets_graph_constrained_clusters_auto_k_detailed",
        "02": "02_candidate_graph_publish_style_v15",
        "03": "03_soft_assignment_v3_biolabel",
    }
    for stage in requested:
        path = OUTPUT_ROOT / stage_outputs[stage]
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    build_selected_adapter()

    if "01" in requested:
        stage01 = load_module(
            LEGACY_SOURCE / "make_v7_4_6_current_clusters_legacy_three_panel.py",
            "nicheforest_stage01_final_embedding",
        )
        patch_stage01(stage01)
        run_module(
            stage01,
            [
                "--bundle",
                str(ROOT / "NicheForest_v7_4_6_all7_reproduction_bundle"),
                "--dense-root",
                str(SELECTED_EMBEDDING),
                "--output",
                str(OUTPUT_ROOT / "01_all_datasets_graph_constrained_clusters_auto_k_detailed"),
                "--datasets",
                *DATASETS,
                "--dpi",
                str(args.dpi),
            ],
        )

    if "02" in requested:
        stage02 = load_module(
            LEGACY_SOURCE / "make_final_candidate_graph_publish_style_v15.py",
            "nicheforest_stage02_final_embedding",
        )
        patch_stage02(stage02)
        run_module(
            stage02,
            [
                "--project-root",
                str(ROOT),
                "--final-root",
                str(SELECTED_ADAPTER),
                "--datasets",
                "all7",
                "--selection-mode",
                "manual",
                "--method",
                "umap",
                "--dim",
                "8",
                "--out-root",
                str(OUTPUT_ROOT / "02_candidate_graph_publish_style_v15"),
                "--dpi",
                str(args.dpi),
            ],
        )
        augment_stage02_metadata()

    if "03" in requested:
        stage03 = load_module(
            LEGACY_SOURCE / "make_soft_assignment_visualization_v3.py",
            "nicheforest_stage03_final_embedding",
        )
        patch_stage03(stage03)
        run_module(
            stage03,
            [
                "--project-root",
                str(ROOT),
                "--final-root",
                str(SELECTED_ADAPTER),
                "--datasets",
                "all",
                "--out-root",
                str(OUTPUT_ROOT / "03_soft_assignment_v3_biolabel"),
                "--dense-root",
                str(SELECTED_EMBEDDING),
                "--dpi",
                str(args.dpi),
            ],
        )

    write_coordinate_audit()
    write_figure_contract()
    print(
        "[FINAL] V7_8_1_EARLY_STAGES_FINAL_EMBEDDING_REBUILD_PASS "
        f"stages={','.join(sorted(requested))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
