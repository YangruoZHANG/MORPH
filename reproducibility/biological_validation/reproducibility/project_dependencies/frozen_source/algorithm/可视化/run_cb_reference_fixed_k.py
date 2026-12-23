#!/usr/bin/env python
"""Run an original CB renderer with fixed accepted display-k on modern data."""
from __future__ import annotations
import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DISPLAY_K = {
    "GSE": 14,
    "GSE193460": 21,
    "GSE245582": 35,
    "xenium_breast": 35,
    "xenium_lung": 34,
    "xenium_melanoma": 32,
    "xenium_pancreatic": 35,
}


def patch_truth_first_biology(module) -> None:
    """Expose the latest metacell truth-first annotations to the CB renderer.

    The exact v7.2 renderer predates ``annotation_label`` / ``major_compartment``
    and otherwise silently labels every modern metacell as unassigned.  This
    adapter creates the aliases expected by that renderer in memory only.
    """
    if not hasattr(module, "build_node_table"):
        return
    original = module.build_node_table
    compartment_label = {
        "tumor_epithelial": "Tumor/Epithelial",
        "lymphoid": "Lymphoid",
        "myeloid": "Myeloid",
        "endothelial_vascular": "Endothelial",
        "stromal_fibroblast": "Stromal/Fibroblast",
        "perivascular_smooth_muscle": "Perivascular/Smooth muscle",
        "unknown": "Mixed/ambiguous",
    }
    fraction_columns = {
        "frac_tumor_epithelial": "Tumor/Epithelial",
        "frac_lymphoid": "Lymphoid",
        "frac_myeloid": "Myeloid",
        "frac_endothelial_vascular": "Endothelial",
        "frac_stromal_fibroblast": "Stromal/Fibroblast",
        "frac_perivascular_smooth_muscle": "Perivascular/Smooth muscle",
    }

    def adapted(adata, dense_root=None, dataset=None):
        obs = adata.obs
        if "dominant_cell_type" not in obs.columns:
            major = obs.get("major_compartment", pd.Series("unknown", index=obs.index)).astype(str)
            major_label = major.map(compartment_label).fillna(major)
            annotation = obs.get("annotation_label", pd.Series("unknown", index=obs.index)).astype(str)
            informative = ~annotation.str.lower().isin({"", "unknown", "unassigned", "nan"})
            obs["dominant_cell_type"] = np.where(informative, annotation, major_label)
        if "cell_type_purity" not in obs.columns:
            annotation = obs.get("annotation_label", pd.Series("unknown", index=obs.index)).astype(str)
            informative = ~annotation.str.lower().isin({"", "unknown", "unassigned", "nan"})
            ann_purity = pd.to_numeric(obs.get("annotation_purity", np.nan), errors="coerce")
            comp_purity = pd.to_numeric(obs.get("compartment_purity", np.nan), errors="coerce")
            obs["cell_type_purity"] = np.where(informative, ann_purity, comp_purity)
        if "cell_type_composition" not in obs.columns:
            available = [(column, label) for column, label in fraction_columns.items() if column in obs.columns]
            compositions = []
            for _, row in obs.iterrows():
                comp = {}
                for column, label in available:
                    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
                    if np.isfinite(value) and float(value) > 0:
                        comp[label] = float(value)
                compositions.append(json.dumps(comp, ensure_ascii=False))
            obs["cell_type_composition"] = compositions
        return original(adata, dense_root=dense_root, dataset=dataset)

    module.build_node_table = adapted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-script", type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    path = args.reference_script.resolve()
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    project_root = None
    for index, value in enumerate(forwarded[:-1]):
        if value == "--project-root":
            project_root = Path(forwarded[index + 1]).resolve()
            break
    from cb_reference_cluster_cache import install_frozen_cluster_loader, prepare_numba_cache
    if project_root is not None:
        prepare_numba_cache(project_root)
    cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed_v2")
    if project_root is not None:
        install_frozen_cluster_loader(cluster_mod, project_root)
    original_loader = cluster_mod.load_cluster_inputs

    def fixed_loader(root, dataset, n_clusters_spec, latent, min_clusters, max_clusters, random_state):
        if n_clusters_spec is None:
            n_clusters_spec = DISPLAY_K.get(str(dataset), int(max_clusters))
        return original_loader(
            root, dataset, n_clusters_spec, latent, min_clusters, max_clusters, random_state
        )

    cluster_mod.load_cluster_inputs = fixed_loader
    spec = importlib.util.spec_from_file_location("_cb_reference_fixed_k_target", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if path.name.startswith("biological_node_trajectory_interpretation"):
        patch_truth_first_biology(module)
    sys.argv = [str(path), *forwarded]
    return int(module.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
