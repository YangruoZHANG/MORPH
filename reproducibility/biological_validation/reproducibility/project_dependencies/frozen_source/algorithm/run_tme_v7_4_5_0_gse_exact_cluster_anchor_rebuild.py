#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v7.4.5.0: exact AMCP cluster anchors; safe Markov-interface gate for GSE.

AMCP selected C08/C48/C47/C29 at *cell-cluster* level.  This program builds every
non-zero Cxx x NicheForest-metacell incidence using canonical cell IDs.  It has no
projection, nearest-neighbour fallback, hard pruning, bridge, annotation or AMCP
rerun.  It intentionally stops before membership/tree construction when the active
v7.3 Markov function cannot accept a root distribution without a representative
metacell/proxy and without changing its one-root semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd


ROOTS = ["C08", "C48", "C47", "C29"]
PROXIES = {"C08": "MC5886", "C48": "MC6048", "C47": "MC3059", "C29": "MC3364"}
EXPECTED_N = 187_215
ZERO_POLICY = {"dtype": "float64", "numerical_zero_tolerance": 1e-12,
               "purpose": "numerical reporting only; never biological absence or a pruning cutoff",
               "solver_residual_policy": "No new solver was executed while interface is blocked."}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash_rows(folder: Path) -> list[dict[str, str]]:
    if not folder.exists():
        return [{"relative_file": "__MISSING__", "sha256": ""}]
    return [{"relative_file": str(p.relative_to(folder)), "sha256": sha256_file(p)}
            for p in sorted(q for q in folder.rglob("*") if q.is_file())]


def ordered_id_hash(values: pd.Index | pd.Series) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def locate_gse(project: Path) -> Path:
    found = sorted((project / "data").rglob("GSE.h5ad"))
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one data/**/GSE.h5ad, found: {found}")
    return found[0]


def protected_folders(project: Path) -> list[Path]:
    outputs = project / "outputs"
    requested = [
        "tme_v7_4_3_5_component_local_origin_all7",
        "tme_v7_4_3_5_component_local_origin_final_freeze",
        "tme_v7_4_4_0_gse_no_hard_pruning_diagnostic",
        "tme_v7_4_4_1_gse_projection_membership_component_audit",
        "tme_v7_4_4_2_gse_exact_root_cell_to_metacell_mapping",
        "tme_v7_4_4_3_gse_amcp_root_cell_recovery_and_exact_rebuild",
    ]
    folders = [outputs / x for x in requested if (outputs / x).exists()]
    folders.extend(sorted(p for p in outputs.iterdir()
                          if p.is_dir() and p.name.startswith("tme_v7_4_4_4")))
    return folders


def write_protected_snapshot(folders: list[Path], path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for folder in folders:
        for row in tree_hash_rows(folder):
            rows.append({"protected_output": folder.name, **row})
    out = pd.DataFrame(rows, columns=["protected_output", "relative_file", "sha256"])
    out.to_csv(path, index=False)
    return out


def frame_metadata(path: Path) -> tuple[int | str, int | str]:
    if path.suffix.lower() != ".csv":
        return "", ""
    try:
        x = pd.read_csv(path, nrows=3)
        # Counting lines gives a stable record without retaining all files in memory.
        with path.open("rb") as f:
            rows = max(0, sum(1 for _ in f) - 1)
        return rows, len(x.columns)
    except Exception:
        return "", ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--output-root", type=Path,
                    default=Path("outputs") / "tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild")
    args = ap.parse_args()
    project = args.project_root.resolve()
    out = args.output_root if args.output_root.is_absolute() else project / args.output_root
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite candidate output: {out}")
    out.mkdir(parents=True, exist_ok=False)

    protected = protected_folders(project)
    before = write_protected_snapshot(protected, out / "PROTECTED_OUTPUT_HASH_BEFORE.csv")

    raw_path = locate_gse(project)
    cluster_path = project / "data" / "cluster_mappings" / "GSE_cell_cluster_mapping.csv"
    metacell_path = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "GSE" / "cell_to_metacell_mapping.csv"
    baseline_gse = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "GSE"
    hist = project / "data" / "AMCP_cluster_level_GSE_from_AMCP_cluster_20260719"
    required_hist = ["GSE_AMCP_v2.1_selected_cluster_roots.csv", "GSE_AMCP_v2.1_cluster_root_scores.csv",
                     "GSE_AMCP_v2.1_adaptive_root_number_search.csv", "GSE_AMCP_v2.1_cluster_msf_tree_edges.csv",
                     "GSE_AMCP_v2.1_root_basin_summary.csv", "GSE_AMCP_v2.1_multiscale_source_basins.csv"]
    paths = [raw_path, cluster_path, metacell_path,
             baseline_gse / "candidate_graph_edges.csv", baseline_gse / "cmi_e_edge_evidence.csv",
             baseline_gse / "biological_node_domains.csv"] + [hist / x for x in required_hist]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Formal input is missing: " + " | ".join(missing))

    raw = ad.read_h5ad(raw_path, backed="r")
    raw_ids = pd.Index(raw.obs_names.astype(str))
    raw_shape = (int(raw.n_obs), int(raw.n_vars))
    spatial_key = "spatial" if "spatial" in raw.obsm else ""
    expression_source = "X" if raw.X is not None else ""
    raw.file.close()
    clusters = pd.read_csv(cluster_path, dtype={"cell": str, "cluster": str})
    metacells = pd.read_csv(metacell_path, dtype={"cell_name": str, "metacell_id": str})
    selected = pd.read_csv(hist / "GSE_AMCP_v2.1_selected_cluster_roots.csv")
    selected_roots = selected.iloc[:, 0].astype(str).tolist() if "root_id" not in selected.columns else selected.root_id.astype(str).tolist()
    if selected_roots != ROOTS:
        raise RuntimeError(f"Historical selected roots must be exactly {ROOTS}, got {selected_roots}")

    manifest_rows: list[dict[str, Any]] = []
    for p in paths:
        rows, cols = frame_metadata(p)
        manifest_rows.append({"absolute_path": str(p.resolve()), "relative_path": str(p.relative_to(project)),
                              "sha256": sha256_file(p), "row_count": rows, "column_count": cols,
                              "cell_count": raw_shape[0] if p == raw_path else "",
                              "metacell_count": int(metacells.metacell_id.nunique()) if p == metacell_path else "",
                              "ordered_cell_id_SHA256": ordered_id_hash(raw_ids) if p == raw_path else "",
                              "sorted_cell_id_SHA256": ordered_id_hash(pd.Index(sorted(raw_ids))) if p == raw_path else "",
                              "selected_root_clusters": "|".join(ROOTS), "expression_source": expression_source if p == raw_path else "",
                              "spatial_key": spatial_key if p == raw_path else "",
                              "metacell_assignment_source": str(metacell_path.relative_to(project)) if p == metacell_path else ""})
    pd.DataFrame(manifest_rows).to_csv(out / "GSE_V7_4_5_0_INPUT_MANIFEST.csv", index=False)
    fingerprint = {"GSE_shape": raw_shape, "selected_root_clusters": ROOTS, "expression_source": expression_source,
                   "spatial_key": spatial_key, "metacell_assignment_source": str(metacell_path.relative_to(project)),
                   "ordered_cell_id_SHA256": ordered_id_hash(raw_ids),
                   "sorted_cell_id_SHA256": ordered_id_hash(pd.Index(sorted(raw_ids))),
                   "input_manifest_sha256": sha256_file(out / "GSE_V7_4_5_0_INPUT_MANIFEST.csv")}
    (out / "GSE_V7_4_5_0_INPUT_FINGERPRINT.json").write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")

    required_cluster_cols = {"cell", "cluster"}
    required_metacell_cols = {"cell_name", "metacell_id"}
    if not required_cluster_cols <= set(clusters.columns) or not required_metacell_cols <= set(metacells.columns):
        raise ValueError("Canonical mapping columns are missing")
    cluster_ids, meta_ids = pd.Index(clusters.cell.astype(str)), pd.Index(metacells.cell_name.astype(str))
    checks = {
        "raw_cell_count": len(raw_ids), "cluster_mapping_cell_count": len(cluster_ids), "metacell_mapping_cell_count": len(meta_ids),
        "expected_cell_count": EXPECTED_N, "raw_unique": raw_ids.is_unique, "cluster_unique": cluster_ids.is_unique,
        "metacell_unique": meta_ids.is_unique, "raw_nonempty": bool((raw_ids != "").all()),
        "cluster_nonempty": bool((cluster_ids != "").all()), "metacell_nonempty": bool((meta_ids != "").all()),
        "all_sets_identical": set(raw_ids) == set(cluster_ids) == set(meta_ids),
        "one_cluster_per_cell": not clusters.cluster.isna().any(), "one_metacell_per_cell": not metacells.metacell_id.isna().any(),
        "cluster_label_format_Cxx": bool(clusters.cluster.astype(str).str.fullmatch(r"C\d{2}").all()),
    }
    pd.DataFrame([{"check": k, "value": v} for k, v in checks.items()]).to_csv(out / "GSE_CELL_ID_ALIGNMENT_AUDIT.csv", index=False)
    (out / "GSE_CELL_MAPPING_INVARIANTS.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    if not all([checks["all_sets_identical"], checks["raw_unique"], checks["cluster_unique"], checks["metacell_unique"],
                checks["one_cluster_per_cell"], checks["one_metacell_per_cell"], checks["cluster_label_format_Cxx"],
                len(raw_ids) == EXPECTED_N == len(cluster_ids) == len(meta_ids)]):
        raise RuntimeError("[FINAL] GSE_V7_4_5_0_BLOCKED_CELL_ID_MISMATCH")

    x = clusters[["cell", "cluster"]].merge(metacells[["cell_name", "metacell_id"]], left_on="cell", right_on="cell_name",
                                                how="inner", validate="one_to_one").drop(columns="cell_name")
    c_sizes = x.groupby("cluster").size().rename("cluster_cell_count")
    m_sizes = x.groupby("metacell_id").size().rename("metacell_cell_count")
    inc = x.groupby(["cluster", "metacell_id"], as_index=False).size().rename(columns={"size": "n_cells_cluster_metacell"})
    inc = inc.merge(c_sizes, left_on="cluster", right_index=True).merge(m_sizes, left_on="metacell_id", right_index=True)
    inc["fraction_of_cluster_in_metacell"] = inc.n_cells_cluster_metacell / inc.cluster_cell_count
    inc["fraction_of_metacell_from_cluster"] = inc.n_cells_cluster_metacell / inc.metacell_cell_count
    inc["jaccard_overlap"] = inc.n_cells_cluster_metacell / (inc.cluster_cell_count + inc.metacell_cell_count - inc.n_cells_cluster_metacell)
    inc = inc.sort_values(["cluster", "n_cells_cluster_metacell", "metacell_id"], ascending=[True, False, True], kind="mergesort")
    inc["cluster_anchor_rank_by_cell_count"] = inc.groupby("cluster").cumcount() + 1
    inc["metacell_cluster_rank_by_cell_count"] = inc.sort_values(["metacell_id", "n_cells_cluster_metacell", "cluster"], ascending=[True, False, True], kind="mergesort").groupby("metacell_id").cumcount().reindex(inc.index).to_numpy() + 1
    inc = inc.rename(columns={"cluster": "cluster_id"})
    inc.to_csv(out / "GSE_CLUSTER_METACELL_INCIDENCE_LONG.csv", index=False)
    matrix = inc.pivot(index="cluster_id", columns="metacell_id", values="n_cells_cluster_metacell").fillna(0).astype(int)
    matrix.to_csv(out / "GSE_CLUSTER_METACELL_INCIDENCE_MATRIX.csv")

    anchors = inc.loc[inc.cluster_id.isin(ROOTS)].copy().rename(columns={"cluster_id": "root_cluster", "metacell_id": "anchor_metacell", "n_cells_cluster_metacell": "n_cells_overlap", "fraction_of_cluster_in_metacell": "cluster_mass_weight", "fraction_of_metacell_from_cluster": "metacell_purity", "cluster_anchor_rank_by_cell_count": "anchor_rank"})
    membership = anchors.groupby("anchor_metacell").root_cluster.agg(lambda z: "|".join(sorted(set(z))))
    shared_n = anchors.groupby("anchor_metacell").root_cluster.nunique()
    anchors["shared_by_n_selected_roots"] = anchors.anchor_metacell.map(shared_n).astype(int)
    anchors["selected_root_memberships_on_this_metacell"] = anchors.anchor_metacell.map(membership)
    anchors = anchors.sort_values(["root_cluster", "anchor_rank"], kind="mergesort")
    if not np.allclose(anchors.groupby("root_cluster").cluster_mass_weight.sum().reindex(ROOTS), 1.0, atol=1e-12, rtol=0):
        raise AssertionError("Exact cluster mass weights do not sum to one")
    anchors.to_csv(out / "GSE_ROOT_CLUSTER_ANCHOR_SETS.csv", index=False)
    shared = anchors.loc[anchors.shared_by_n_selected_roots > 1].sort_values(["anchor_metacell", "root_cluster"])
    shared.to_csv(out / "GSE_SHARED_ROOT_ANCHORS.csv", index=False)

    summary_rows = []
    proxy_rows = []
    for root in ROOTS:
        a = anchors.loc[anchors.root_cluster == root].copy()
        w = a.cluster_mass_weight.to_numpy(float)
        entropy = -float(np.sum(w * np.log(w)))
        proxy = PROXIES[root]
        hit = a.loc[a.anchor_metacell == proxy]
        proxy_w = float(hit.cluster_mass_weight.iloc[0]) if len(hit) else 0.0
        proxy_purity = float(hit.metacell_purity.iloc[0]) if len(hit) else 0.0
        proxy_rank = int(hit.anchor_rank.iloc[0]) if len(hit) else -1
        summary_rows.append({"root_cluster": root, "cluster_cell_count": int(a.cluster_cell_count.iloc[0]), "n_anchor_metacells": len(a),
                             "effective_anchor_number": float(np.exp(entropy)), "anchor_entropy": entropy,
                             "max_single_anchor_weight": float(w.max()), "cumulative_weight_top1": float(w[:1].sum()),
                             "cumulative_weight_top5": float(w[:5].sum()), "cumulative_weight_top10": float(w[:10].sum()),
                             "n_shared_anchor_metacells": int((a.shared_by_n_selected_roots > 1).sum()),
                             "n_anchor_graph_components": "NOT_COMPUTED_INTERFACE_BLOCKED", "historical_proxy_metacell": proxy,
                             "historical_proxy_in_anchor_set": bool(len(hit)), "historical_proxy_weight": proxy_w,
                             "historical_proxy_purity": proxy_purity, "historical_proxy_rank": proxy_rank})
        proxy_rows.append({"root_cluster": root, "historical_xy_type_proxy_metacell": proxy, "historical_proxy_in_true_anchor_set": bool(len(hit)),
                           "historical_proxy_anchor_weight": proxy_w, "historical_proxy_purity": proxy_purity,
                           "historical_proxy_anchor_rank": proxy_rank, "formal_runtime_usage": "FORBIDDEN_HISTORICAL_COMPARISON_ONLY"})
    pd.DataFrame(summary_rows).to_csv(out / "GSE_ROOT_CLUSTER_ANCHOR_SUMMARY.csv", index=False)
    pd.DataFrame(proxy_rows).to_csv(out / "GSE_HISTORICAL_PROXY_VS_EXACT_ANCHORS.csv", index=False)
    (out / "GSE_NUMERICAL_ZERO_POLICY.json").write_text(json.dumps(ZERO_POLICY, indent=2), encoding="utf-8")

    markov = project / "algorithm" / "CASCAT-MR-CMI-E-Gate_v7.4.4.0_gse_no_hard_pruning_diagnostic" / "cascat_v7_3_biological_markov.py"
    source = markov.read_text(encoding="utf-8")
    required_tokens = ["def process_constrained_absorbing_markov", "roots: list[int]", "root_mask", "A_raw[valid] /= denom[valid]", "A_raw[int(a), k] = 1.0"]
    if not all(t in source for t in required_tokens):
        raise RuntimeError("Active Markov source audit cannot find expected interface tokens")
    # This numeric witness records that the active row-normalisation operator is non-additive.
    u, v = np.asarray([0.8, 0.2]), np.asarray([0.2, 0.8])
    n = lambda z: z / z.sum()
    nonadditive = n(u + v) - (n(u) + n(v))
    linearity = pd.DataFrame([
        {"test": "row_normalisation_nonadditivity_witness", "left": "normalize(u+v)", "right": "normalize(u)+normalize(v)",
         "max_abs_difference": float(np.max(np.abs(nonadditive))), "mean_abs_difference": float(np.mean(np.abs(nonadditive))),
         "tolerance_max": 1e-10, "tolerance_mean": 1e-12, "result": "FAIL", "reason": "Current A_raw is row-normalized after multi-root score construction; it is not a linear source-response basis."},
        {"test": "single_anchor_core_contract", "left": "one anchor in _absorbing_membership_on_component", "right": "anchor-conditioned diffusion response",
         "max_abs_difference": np.nan, "mean_abs_difference": np.nan, "tolerance_max": 1e-10, "tolerance_mean": 1e-12, "result": "FAIL_INTERFACE",
         "reason": "The existing helper returns 1.0 for every node when K==1, so it does not expose an independent single-anchor response that can be mixed."},
        {"test": "one_hot_backward_compatibility", "left": "candidate cluster-anchor interface", "right": "existing root-index interface",
         "max_abs_difference": np.nan, "mean_abs_difference": np.nan, "tolerance_max": 1e-10, "tolerance_mean": 1e-12, "result": "NOT_RUN_BLOCKED",
         "reason": "No unique root metacell exists for a cluster; selecting one would be the forbidden historical proxy/WTA operation."},
    ])
    linearity.to_csv(out / "GSE_MULTI_ANCHOR_LINEARITY_VALIDATION.csv", index=False)
    linearity.loc[linearity.test == "one_hot_backward_compatibility"].to_csv(out / "GSE_ONE_HOT_BACKWARD_COMPATIBILITY_AUDIT.csv", index=False)
    audit = """# GSE Markov root-interface audit\n\n## Active interface\n\n`process_constrained_absorbing_markov(n_nodes, trajectory_edges, roots, node_domains, cfg, root_profiles, root_anchor_sets, root_local_affinity)` accepts `roots: list[int]`: one concrete metacell index per biological root. It reads the representative node's compartment, builds a representative-root local-affinity field and root mask, then treats anchor nodes as absorbing states during multi-root competition. Membership is absorption probability **to** competing root anchors, not a linear outward flow from a cluster distribution.\n\n## Why a safe weighted-cluster extension is unavailable\n\nThe function has no argument for `cluster_id`, `anchor_weights`, or a cluster-level biological profile. Its `root_anchor_sets` are auxiliary anchors attached to an already-required representative `root`; they do not remove that root. The routine then (1) changes the absorbing boundary set jointly for all roots, (2) applies root-specific affinity/masks, (3) normalizes `A_raw` across roots per node, and (4) forces every anchor and representative root to one-hot. `apply_biological_root_mask` repeats cross-root normalization and `sharpen_membership` is another nonlinear transform. Thus neither `A_raw`, `A_bio`, `A_sharp`, active assignment nor primary assignment is an additively composable single-anchor response.\n\nThe lower helper also explicitly returns a column of ones when there is one anchor. Therefore it cannot supply the required `A_raw^(c,m)` diffusion response. Passing all anchors as simultaneous hard absorbing states would change the boundary-condition competition; choosing a representative anchor would be the prohibited proxy/WTA workaround.\n\n## Required method refactor before rebuild\n\nA future implementation must define cluster-level biological compatibility independently of any representative metacell, expose an *unnormalized* multi-right-hand-side absorbing-probability basis with a fixed boundary convention, mix the source weights before a single documented competition normalization, and prove one-hot equivalence to the old full multi-root solver. Until then, membership, candidate components and MST are intentionally not recomputed.\n"""
    (out / "GSE_MARKOV_ROOT_INTERFACE_AUDIT.md").write_text(audit, encoding="utf-8")
    (out / "GSE_AMCP_UPSTREAM_USAGE_AUDIT.md").write_text("# AMCP upstream usage\n\nOnly the frozen selected root clusters, score/adaptive-K/MSF/basin tables and exact cell→Cxx membership are inputs. AMCP was not rerun; its scores, root selection, MSF and basins were not changed. No annotation was run.\n", encoding="utf-8")
    report = """# GSE v7.4.5.0 exact cluster-anchor rebuild — blocked safely\n\nExact canonical-cell alignment passed and every non-zero cluster×metacell incidence has been preserved. C08/C48/C47/C29 are represented as complete weighted distributions with cluster mass weights, never with spatial projection or a proxy root.\n\nThe required weighted membership/rebuild is **not** run. The active Markov interface requires one representative metacell per root and is nonlinear after root competition; it cannot be generalized by the requested weighted-anchor sum while preserving existing one-hot semantics. No components, candidate edges, MSTs, trajectories, or biological conclusions are reported for this candidate.\n\nThis is a formal interface blocker, not evidence that any root collapsed, shared a basin, or represented an independent trajectory.\n"""
    (out / "GSE_V7_4_5_0_FINAL_REPORT.md").write_text(report, encoding="utf-8")

    after = write_protected_snapshot(protected, out / "PROTECTED_OUTPUT_HASH_AFTER.csv")
    comparison = before.merge(after, on=["protected_output", "relative_file"], how="outer", suffixes=("_before", "_after"), indicator=True)
    comparison["unchanged"] = (comparison._merge == "both") & (comparison.sha256_before == comparison.sha256_after)
    comparison.to_csv(out / "PROTECTED_OUTPUT_HASH_COMPARISON.csv", index=False)
    if not bool(comparison.unchanged.all()):
        raise RuntimeError("Protected historical output hash changed")
    print("[PASS] AMCP_ROOTS_USED_AS_CELL_CLUSTERS")
    print("[PASS] EXACT_CELL_CLUSTER_METACELL_ALIGNMENT")
    print("[PASS] CLUSTER_METACELL_INCIDENCE_BUILT")
    print("[PASS] WEIGHTED_ROOT_ANCHORS_SUM_TO_ONE")
    print("[PASS] HISTORICAL_PROXY_MAPPING_REMOVED")
    print("[PASS] NO_ANNOTATION")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print("[FINAL] GSE_V7_4_5_0_BLOCKED_MARKOV_INTERFACE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
