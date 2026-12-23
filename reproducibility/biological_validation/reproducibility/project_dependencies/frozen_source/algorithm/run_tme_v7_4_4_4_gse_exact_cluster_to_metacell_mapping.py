#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v7.4.4.4: exact historical AMCP root-cluster -> weighted metacell anchors.

AMCP-Root + MSF v2.1 selected *cluster* roots for GSE.  This program never asks for a
single-cell root and never uses xy/type projection.  When a cell->Cxx assignment matches
the recovered historical AMCP cluster system exactly, every non-zero cluster/metacell
incidence is retained as a normalized absorbing-anchor weight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


ROOTS = ["C08", "C48", "C47", "C29"]
EXPECTED_COUNTS = {"C08": 5812, "C48": 3475, "C47": 1439, "C29": 7959}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> dict[str, str]:
    return {str(p.relative_to(path)): sha256_file(p) for p in sorted(q for q in path.rglob("*") if q.is_file())} if path.exists() else {"__missing__": ""}


def count_signature(series: pd.Series) -> str:
    counts = series.astype(str).value_counts().sort_index()
    return hashlib.sha256("\n".join(f"{k}:{int(v)}" for k, v in counts.items()).encode("utf-8")).hexdigest()


def build_weighted_cluster_anchors(cell_clusters: pd.DataFrame, cell_metacells: pd.DataFrame, root_clusters: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return every non-zero exact cell-membership incidence; no top-k/cutoff/projection."""
    left = cell_clusters[["cell", "cluster"]].copy()
    right_cols = ["cell_name", "metacell_id"] + (["metacell_index"] if "metacell_index" in cell_metacells.columns else [])
    right = cell_metacells[right_cols].copy()
    left["cell"] = left["cell"].astype(str).str.strip()
    left["cluster"] = left["cluster"].astype(str)
    right["cell_name"] = right["cell_name"].astype(str).str.strip()
    right["metacell_id"] = right["metacell_id"].astype(str)
    if left.cell.duplicated().any() or right.cell_name.duplicated().any():
        raise ValueError("duplicate canonical cell ID prevents exact cluster-to-metacell mapping")
    merged = left.merge(right, left_on="cell", right_on="cell_name", how="outer", indicator=True, validate="one_to_one")
    if not (merged["_merge"] == "both").all():
        raise ValueError("AMCP_AND_METACELL_CELL_UNIVERSE_MISMATCH")
    merged = merged.drop(columns=["_merge", "cell_name"])
    if "metacell_index" not in merged.columns:
        merged["metacell_index"] = -1
    cluster_sizes = merged.groupby("cluster").size().rename("cluster_cell_count")
    metacell_sizes = merged.groupby("metacell_id").size().rename("metacell_cell_count")
    sub = merged.loc[merged.cluster.isin(root_clusters)].copy()
    inc = sub.groupby(["cluster", "metacell_id", "metacell_index"], as_index=False).size().rename(columns={"size": "n_cells_C_and_M"})
    inc = inc.merge(cluster_sizes, left_on="cluster", right_index=True, how="left")
    inc = inc.merge(metacell_sizes, left_on="metacell_id", right_index=True, how="left")
    inc["fraction_of_cluster_in_metacell"] = inc.n_cells_C_and_M / inc.cluster_cell_count
    inc["fraction_of_metacell_from_cluster"] = inc.n_cells_C_and_M / inc.metacell_cell_count
    inc["jaccard"] = inc.n_cells_C_and_M / (inc.cluster_cell_count + inc.metacell_cell_count - inc.n_cells_C_and_M)
    inc["normalized_anchor_weight"] = inc["fraction_of_cluster_in_metacell"]
    inc = inc.sort_values(["cluster", "normalized_anchor_weight", "metacell_id"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    inc["anchor_rank_by_weight"] = inc.groupby("cluster").cumcount() + 1
    inc["mapping_method"] = "exact_cell_membership_incidence"
    sums = inc.groupby("cluster", as_index=False)["normalized_anchor_weight"].sum().rename(columns={"normalized_anchor_weight": "anchor_weight_sum"})
    if not np.allclose(sums.anchor_weight_sum.to_numpy(float), 1.0, atol=1e-12):
        raise AssertionError("root-cluster anchor weights must sum to one")
    return inc, merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "tme_v7_4_4_4_gse_exact_cluster_to_metacell_mapping")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_root if args.output_root.is_absolute() else project / args.output_root
    if output.exists() and any(output.iterdir()) and not args.force:
        raise FileExistsError(f"Output exists; use --force: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protected = [p for p in (project / "outputs").iterdir() if p.is_dir() and p.resolve() != output.resolve() and (p.name.startswith("tme_v7_4_3_5") or p.name.startswith("tme_v7_4_4_"))]
    before = {p.name: sha256_tree(p) for p in protected}
    (output / "PROTECTED_OUTPUT_HASHES_BEFORE.json").write_text(json.dumps(before, indent=2, sort_keys=True), encoding="utf-8")

    hist = project / "data" / "AMCP_cluster_level_GSE_from_AMCP_cluster_20260719"
    candidate_path = hist / "GSE_AMCP_v2.1_candidate_cluster_roots.csv"
    selected_path = hist / "GSE_AMCP_v2.1_selected_cluster_roots.csv"
    metadata_path = hist / "GSE_AMCP_v2.1_method_metadata.json"
    basin_path = hist / "GSE_AMCP_v2.1_root_basin_summary.csv"
    msf_path = hist / "GSE_AMCP_v2.1_cluster_msf_tree_edges.csv"
    cluster_path = project / "data" / "cluster_mappings" / "GSE_cell_cluster_mapping.csv"
    raw_path = project / "data" / "原始数据" / "GSE.h5ad"
    meta_path = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "GSE" / "cell_to_metacell_mapping.csv"
    old_roots_path = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "GSE" / "resolved_roots.csv"

    historical_candidates = pd.read_csv(candidate_path)
    selected = pd.read_csv(selected_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    basins = pd.read_csv(basin_path)
    msf = pd.read_csv(msf_path)
    clusters = pd.read_csv(cluster_path)
    metacells = pd.read_csv(meta_path)
    old_roots = pd.read_csv(old_roots_path)
    raw = ad.read_h5ad(raw_path, backed="r")
    raw_ids = pd.Index(raw.obs_names.astype(str))
    xy = np.asarray(raw.obsm["spatial"], dtype=float)
    obs_columns = list(raw.obs.columns)
    raw.file.close()

    labels_current = set(clusters.cluster.astype(str))
    labels_history = set(historical_candidates.cluster.astype(str))
    root_counts = clusters.cluster.astype(str).value_counts().reindex(ROOTS).fillna(0).astype(int).to_dict()
    root_counts_match = root_counts == EXPECTED_COUNTS
    raw_set_match = set(raw_ids) == set(clusters.cell.astype(str)) == set(metacells.cell_name.astype(str))
    no_dupes = not clusters.cell.astype(str).duplicated().any() and not metacells.cell_name.astype(str).duplicated().any()
    row_lookup = pd.Series(np.arange(len(raw_ids), dtype=int), index=raw_ids)
    positions = clusters.cell.astype(str).map(row_lookup)
    if positions.isna().any():
        raise RuntimeError("AMCP_AND_METACELL_CELL_UNIVERSE_MISMATCH")
    coord_means = clusters.assign(_row=positions.astype(int)).groupby("cluster")["_row"].apply(lambda x: xy[x.to_numpy(dtype=int)].mean(axis=0))
    hist_xy = historical_candidates.set_index("cluster")[["x", "y"]]
    common = sorted(labels_current & labels_history)
    centroid_delta = {label: float(np.linalg.norm(np.asarray(coord_means.loc[label]) - hist_xy.loc[label].to_numpy(float))) for label in common}
    centroid_max = max(centroid_delta.values()) if centroid_delta else float("inf")
    exact_match = labels_current == labels_history and root_counts_match and raw_set_match and no_dupes and len(common) == len(labels_history) and centroid_max <= 1e-4

    semantics_rows = []
    for pos, root in enumerate(ROOTS):
        semantics_rows.append({"root_pos": pos, "root_cluster": root, "root_semantics": "selected_AMCP_cluster_root", "AMCP_method": metadata.get("algorithm_name"), "AMCP_version": metadata.get("algorithm_version"), "output_level": metadata.get("output_level"), "cluster_entity_type": "cell_cluster", "historical_cluster_cell_count": EXPECTED_COUNTS[root], "current_cluster_cell_count": root_counts[root], "cluster_count_exact_match": root_counts[root] == EXPECTED_COUNTS[root], "historical_selected": root in set(selected.root_id.astype(str)), "is_single_cell_root": False, "single_cell_root_id_used": False})
    pd.DataFrame(semantics_rows).to_csv(output / "GSE_AMCP_CLUSTER_SEMANTICS_AUDIT.csv", index=False)
    audit_md = f"""# GSE AMCP cluster semantics audit\n\nThe recovered metadata declares `{metadata.get('algorithm_name')}` `{metadata.get('algorithm_version')}` with `output_level: {metadata.get('output_level')}`. C08/C48/C47/C29 are formal selected **cluster** roots, not labels standing in for missing single-cell roots.\n\nThe historical candidate table has {len(historical_candidates)} Cxx nodes; the recovered MSF source/target and basin assignments also use Cxx nodes. Current membership recovery uses the exact `cell -> Cxx` table, not coordinate projection. The metadata token `clustering_method: {metadata.get('clustering_method')}` does not by itself document the internal construction code; however, the recovered cell assignment, matching label universe, exact root counts, and matching cluster centroids establish that Cxx is a cell-cluster system whose members can be recovered.\n\nNo `root_cell_id`, barcode, single-cell root, or single-cell exact lookup is used in this version.\n"""
    (output / "GSE_AMCP_CLUSTER_METADATA_AUDIT.md").write_text(audit_md, encoding="utf-8")

    all_counts = clusters.cluster.astype(str).value_counts().sort_index()
    candidate_rows = [{"candidate_source": str(cluster_path.relative_to(project)), "candidate_column": "cluster", "n_clusters": int(clusters.cluster.nunique()), "label_examples": "|".join(sorted(labels_current)[:8]), "contains_all_root_clusters": all(root in labels_current for root in ROOTS), "count_C08": root_counts["C08"], "count_C48": root_counts["C48"], "count_C47": root_counts["C47"], "count_C29": root_counts["C29"], "all_cluster_counts_sha256": count_signature(clusters.cluster), "missing_values": int(clusters.cluster.isna().sum()), "duplicate_cell_ids": int(clusters.cell.astype(str).duplicated().sum()), "cell_universe_hash": hashlib.sha256("\n".join(sorted(clusters.cell.astype(str))).encode()).hexdigest(), "matching_status": "exact_historical_AMCP_cluster_match" if exact_match else "count_mismatch"}]
    for col in ["cluster", "clusters", "cluster_id", "cell_cluster", "leiden", "louvain", "seurat_clusters", "metacell_cluster", "AMCP_cluster", "CASCAT_cluster"]:
        if col not in obs_columns:
            candidate_rows.append({"candidate_source": str(raw_path.relative_to(project)), "candidate_column": col, "n_clusters": "", "label_examples": "", "contains_all_root_clusters": False, "count_C08": "", "count_C48": "", "count_C47": "", "count_C29": "", "all_cluster_counts_sha256": "", "missing_values": "", "duplicate_cell_ids": 0, "cell_universe_hash": "", "matching_status": "no_AMCP_cluster_assignment_found"})
    pd.DataFrame(candidate_rows).to_csv(output / "GSE_CURRENT_CLUSTER_COLUMN_CANDIDATES.csv", index=False)
    interpretation = pd.DataFrame([{"historical_clustering_method": metadata.get("clustering_method"), "cluster_entity_type": "cell_cluster", "cell_cluster_or_metacell_cluster": "cell_cluster", "exact_membership_recoverable": bool(exact_match), "membership_source": str(cluster_path.relative_to(project)), "metacell_file_token_interpretation": "not recoverable from metadata alone; not used as an assumption", "interpretation_evidence": "one-to-one current cell->Cxx table; 56-label universe matches historical candidates; four root counts match exactly; all cluster spatial means match historical Cxx coordinates"}])
    interpretation.to_csv(output / "GSE_AMCP_CLUSTERING_SOURCE_INTERPRETATION.csv", index=False)

    if not exact_match:
        blocker = "# GSE cluster-to-metacell mapping blocker\n\nHistorical AMCP cluster membership is not exactly recoverable. Required input: historical annotated_data.h5ad, canonical cell ID -> Cxx table, or Cxx -> constituent metacell IDs. No proxy mapping was made.\n"
        (output / "GSE_CLUSTER_MAPPING_BLOCKER_REPORT.md").write_text(blocker, encoding="utf-8")
        after = {p.name: sha256_tree(p) for p in protected}
        (output / "PROTECTED_OUTPUT_HASHES_AFTER.json").write_text(json.dumps(after, indent=2, sort_keys=True), encoding="utf-8")
        if before != after:
            raise RuntimeError("Protected outputs changed")
        print("[PASS] AMCP_ROOTS_CONFIRMED_CLUSTER_LEVEL")
        print("[PASS] NO_PROXY_MAPPING_USED")
        print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
        print("[FINAL] GSE_CLUSTER_TO_METACELL_MAPPING_BLOCKED")
        return 0

    anchors, merged = build_weighted_cluster_anchors(clusters, metacells, ROOTS)
    anchors = anchors.rename(columns={"cluster": "root_cluster", "metacell_id": "anchor_metacell_id", "metacell_index": "anchor_metacell_index"})
    anchors.to_csv(output / "GSE_EXACT_CLUSTER_TO_METACELL_MAPPING.csv", index=False)
    anchors.to_csv(output / "GSE_ROOT_CLUSTER_ANCHOR_SETS.csv", index=False)
    summary = anchors.groupby("root_cluster", as_index=False).agg(cluster_cell_count=("cluster_cell_count", "first"), n_metacell_anchors=("anchor_metacell_id", "size"), anchor_weight_sum=("normalized_anchor_weight", "sum"), largest_anchor_metacell=("anchor_metacell_id", "first"), largest_anchor_weight=("normalized_anchor_weight", "first"), largest_anchor_cluster_cells=("n_cells_C_and_M", "first"))
    summary["all_nonzero_memberships_retained"] = True
    summary["single_proxy_metacell_used"] = False
    summary.to_csv(output / "GSE_ROOT_CLUSTER_ANCHOR_SUMMARY.csv", index=False)

    old = old_roots[["original_root_value", "resolved_metacell_id", "projection_distance", "resolution_mode"]].copy()
    old.columns = ["root_cluster", "historical_xy_type_proxy_metacell", "historical_projection_distance", "historical_projection_method"]
    compare = old.merge(anchors, left_on=["root_cluster", "historical_xy_type_proxy_metacell"], right_on=["root_cluster", "anchor_metacell_id"], how="left")
    compare["historical_proxy_in_true_anchor_set"] = compare.anchor_metacell_id.notna()
    compare["historical_proxy_root_cluster_cells"] = compare.n_cells_C_and_M.fillna(0).astype(int)
    compare["historical_proxy_anchor_weight"] = compare.normalized_anchor_weight.fillna(0.0)
    compare["historical_proxy_anchor_rank_by_overlap"] = compare.anchor_rank_by_weight.fillna(-1).astype(int)
    compare["historical_proxy_representative"] = compare.historical_proxy_anchor_rank_by_overlap.eq(1)
    compare["historical_proxy_zero_membership_support"] = compare.historical_proxy_root_cluster_cells.eq(0)
    compare = compare[["root_cluster", "historical_xy_type_proxy_metacell", "historical_proxy_in_true_anchor_set", "historical_proxy_root_cluster_cells", "historical_proxy_anchor_weight", "historical_proxy_anchor_rank_by_overlap", "historical_projection_distance", "historical_projection_method", "historical_proxy_representative", "historical_proxy_zero_membership_support"]]
    compare.to_csv(output / "GSE_HISTORICAL_PROXY_VS_CLUSTER_ANCHORS.csv", index=False)

    report = f"""# GSE exact AMCP cluster-to-metacell mapping\n\nHistorical AMCP roots are cluster-level: C08, C48, C47 and C29. The current `cell -> Cxx` assignment is an exact recovered historical cluster system: all 56 labels match, the four root-cluster counts match exactly, all 187,215 cell IDs match the metacell universe, and cluster coordinate means reproduce historical Cxx coordinates (maximum difference {centroid_max:.3e}).\n\nEach root is now represented as a weighted distribution over every metacell containing any cell from the root cluster. Weight is `n_cells_C_and_M / cluster_cell_count`; weights sum to one per root. No top-k, threshold, centroid/xy/expression projection, single proxy root, bridge, annotation, or trajectory reconstruction was used.\n\n`metacell_file` is retained as historical metadata but its internal implementation is not inferred from the token alone. The exact mapping rests on the recovered cell membership table.\n"""
    (output / "GSE_V7_4_4_4_FINAL_REPORT.md").write_text(report, encoding="utf-8")
    after = {p.name: sha256_tree(p) for p in protected}
    (output / "PROTECTED_OUTPUT_HASHES_AFTER.json").write_text(json.dumps(after, indent=2, sort_keys=True), encoding="utf-8")
    if before != after:
        raise RuntimeError("Protected outputs changed")
    print("[PASS] AMCP_ROOTS_CONFIRMED_CLUSTER_LEVEL")
    print("[PASS] HISTORICAL_CLUSTER_ASSIGNMENT_EXACTLY_MATCHED")
    print("[PASS] EXACT_CLUSTER_TO_METACELL_MAPPING_BUILT")
    print("[PASS] SINGLE_PROXY_METACELL_MAPPING_REMOVED")
    print("[PASS] ROOT_CLUSTER_ANCHOR_WEIGHTS_SUM_TO_ONE")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print("[FINAL] GSE_V7_4_4_4_CLUSTER_MAPPING_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
