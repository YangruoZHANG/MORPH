#!/usr/bin/env python3
"""Create inventory, hash, and provenance manifests for the complete package."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "outputs/NicheForest_current_frozen_complete_package_20260812"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def role(path: Path) -> str:
    first = path.relative_to(PACKAGE).parts[0]
    return {
        "code": "algorithm_or_scorer_code",
        "results": "complete_frozen_result_asset",
        "figures": "figure_or_figure_source_data",
        "documents": "current_interpretation_document",
        "inputs": "copied_visualization_input",
        "markdown": "package_documentation",
        "manifests": "package_manifest",
    }.get(first, "package_root")


def original_source(relative: Path) -> str:
    text = relative.as_posix()
    mappings = [
        ("results/NicheForest_paper_frozen_candidate/", "outputs/NicheForest_paper_frozen_candidate/"),
        ("figures/paper_main_composites_same_style_final/", "outputs/CB_figure/paper_main_composites_same_style_final/"),
        ("figures/sim_K2_sep_tree_process_panels/", "outputs/sim_K2_sep_tree_process_panels/"),
        ("code/final_tree_method_development/", "algorithm/experimental/final_tree_method_development/"),
        ("code/validation/", "algorithm/validation/"),
        ("code/visualization/", "algorithm/visualization/"),
        ("code/finalization/", "algorithm/finalization/"),
        ("code/reporting/", "algorithm/reporting/"),
        ("code/run_nicheforest_paper_candidate.py", "algorithm/run_nicheforest_paper_candidate.py"),
        ("code/visualize_sim_k2_sep_tree_process.py", "algorithm/experimental/visualize_sim_k2_sep_tree_process.py"),
        ("code/unified_eval_kit/", "D:/desktop/FYP/BASE_CASCAT/algorithms/unified_eval_kit/"),
        ("inputs/visualization/metacell_adata.h5ad", "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad"),
        ("inputs/visualization/xenium_breast_metacells_selected_umap.csv", "outputs/v7_8_1_frozen_A0_trajectory_aware_embedding/xenium_breast/xenium_breast_metacells_selected_umap.csv"),
        ("documents/", "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation/"),
    ]
    for prefix, source in mappings:
        if text == prefix or text.startswith(prefix):
            return source + text[len(prefix):]
    if text.startswith("markdown/") or text == "README.md":
        return "created_for_complete_package"
    return "copied_or_generated_inside_package"


def main() -> None:
    manifest_dir = PACKAGE / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    excluded = {
        manifest_dir / "PACKAGE_FILE_MANIFEST.csv",
        manifest_dir / "PACKAGE_SHA256_MANIFEST.csv",
        manifest_dir / "ORIGINAL_PATH_PROVENANCE.csv",
    }
    files = sorted(
        path
        for path in PACKAGE.rglob("*")
        if path.is_file()
        and path not in excluded
        and not path.name.startswith("~$")
    )
    inventory = []
    hashes = []
    provenance = []
    for path in files:
        relative = path.relative_to(PACKAGE)
        digest = sha256(path)
        inventory.append({
            "relative_path": relative.as_posix(),
            "role": role(path),
            "size_bytes": path.stat().st_size,
            "extension": path.suffix.lower(),
        })
        hashes.append({"relative_path": relative.as_posix(), "sha256": digest})
        provenance.append({
            "relative_path": relative.as_posix(),
            "original_source": original_source(relative),
        })
    for name, rows in [
        ("PACKAGE_FILE_MANIFEST.csv", inventory),
        ("PACKAGE_SHA256_MANIFEST.csv", hashes),
        ("ORIGINAL_PATH_PROVENANCE.csv", provenance),
    ]:
        with (manifest_dir / name).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print({"files_hashed": len(files), "bytes": sum(x["size_bytes"] for x in inventory)})


if __name__ == "__main__":
    main()
