#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Final post-soft trajectory biological explanation for GSE245582.

Reuses biological_node_trajectory_interpretation.py for the accepted
root-wise plotting layout, forces the final selected backbone topology, and
injects v6.3 display_label values after soft assignment.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parents[1]
for p in [ALGORITHM_ROOT, ALGORITHM_ROOT / "建树", ALGORITHM_ROOT / "可视化", ALGORITHM_ROOT / "标签"]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

import biological_node_trajectory_interpretation as bio
from postsoft_biological_explanation_utils import (
    DATASET,
    LABEL_VERSION,
    clean_label,
    common_parser,
    edge_key,
    ensure_structure,
    label_for,
    label_map,
    load_coordinates,
    load_final_pseudotime,
    load_v63_labels,
    major_for,
    normalize_path,
    normalize_pt,
    output_root,
    parse_int,
    process_class,
    read_csv,
    run_dir,
    standardize_edges,
    write_md,
)


def patch_biological_backbone(project_root: Path, final_root: Path, ann_map: dict[int, dict]) -> None:
    original_build_node_table = bio.build_node_table

    def build_node_table_v63(adata, dense_root=None, dataset=None):
        node_table, comp, prog, X, Z, genes = original_build_node_table(adata, dense_root=dense_root, dataset=dataset)
        node_table = node_table.copy()
        node_table["backbone_biological_label"] = node_table.get("biological_label", "")
        node_table["backbone_canonical_cell_type"] = node_table.get("canonical_cell_type", "")
        node_ids = node_table["node_name"].map(parse_int)
        node_table["node_id"] = node_ids
        node_table["biological_label"] = [
            label_for(ann_map, node) or clean_label(old)
            for node, old in zip(node_ids, node_table["backbone_biological_label"])
        ]
        node_table["canonical_cell_type"] = [
            major_for(ann_map, node) or clean_label(old)
            for node, old in zip(node_ids, node_table["backbone_canonical_cell_type"])
        ]
        node_table["label_version"] = LABEL_VERSION
        return node_table, comp, prog, X, Z, genes

    def try_load_cluster_projection_fast(project_root_in, final_root_in, dense_root, dataset, node_table, random_state, min_clusters, max_clusters):
        coords, coord_source = load_coordinates(project_root, final_root, DATASET)
        bg = pd.DataFrame(
            {
                "umap_1": coords["x"].astype(float),
                "umap_2": coords["y"].astype(float),
                "node_name": coords["node_id"].map(lambda x: f"MC_{int(x):05d}"),
                "cluster_label": "Frozen metacell coordinate",
                "cell_type": "Unassigned",
            }
        )
        node_coords = bg[["node_name", "umap_1", "umap_2"]].copy()
        return bg, node_coords, None

    def plot_root_story_svg(dataset: str, root_pos: int, bg: pd.DataFrame, node_table: pd.DataFrame, comp: pd.DataFrame,
                            edges: pd.DataFrame, X: np.ndarray, genes: list[str], out_dir: Path, dpi: int):
        traj = bio.trajectory_nodes(root_pos, edges, node_table)
        if traj.empty:
            return None
        marker_df = bio.marker_landscape_for_root(root_pos, traj, node_table, X, genes)
        summary_text = bio.summarize_root(root_pos, traj, comp, marker_df)

        fig = plt.figure(figsize=(16.5, 11.0), facecolor="white")
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.42], hspace=0.22, wspace=0.20)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        bio.draw_root_state_distribution_landscape(ax_a, root_pos, traj, node_table, comp)
        bio.draw_cluster_trajectory_map(ax_b, dataset, root_pos, bg, node_table, edges)
        bio.draw_text_panel(ax_c, summary_text)

        fig.suptitle(f"{dataset}: root R{root_pos} biological trajectory interpretation", fontsize=16.0, weight="bold", y=0.99)
        fig.text(
            0.012,
            0.010,
            "Left panel: ordered v6.3 biological state distribution along final pseudotime. Right panel: cluster-colored UMAP trajectory map. Bottom: root-level biological interpretation.",
            fontsize=7.5,
            color=bio.MUTED,
        )
        out_base = out_dir / f"{dataset}_root_R{root_pos}_biological_story_v7_2"
        fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
        plt.close(fig)

        return {
            "dataset": dataset,
            "root_pos": int(root_pos),
            "n_nodes": int(len(traj)),
            "dominant_classes": ", ".join(bio.dominant_trajectory_celltypes(comp, traj["node_name"].tolist(), top_n=4)),
            "summary_text": summary_text,
            "state_sequence": " -> ".join(traj["biological_label"].astype(str).tolist()),
            "label_version": LABEL_VERSION,
        }

    bio.build_node_table = build_node_table_v63
    bio.try_load_cluster_projection = try_load_cluster_projection_fast
    bio.plot_root_story = plot_root_story_svg


def run_backbone(project_root: Path, final_root: Path, out_root_: Path, ann_map: dict[int, dict]) -> dict:
    patch_biological_backbone(project_root, final_root, ann_map)
    args = argparse.Namespace(
        out_root=out_root_ / "04_final_trajectory_biology" / "figures" / "backbone_v7_2",
        edge_source="final_selected_backbone_tree_edges.csv",
        max_background_points=90000,
        random_state=20260709,
        cluster_min_clusters=14,
        cluster_max_clusters=35,
        dpi=300,
    )
    dense_root = project_root / "outputs" / "raw_cell_dense_embedding_bundle"
    return bio.run_one(project_root, final_root, dense_root, DATASET, args)


def cmi_label_by_edge(rd: Path) -> dict[tuple[int, int, int], str]:
    cmi = standardize_edges(read_csv(rd / "cmi_e_edge_evidence.csv"))
    out = {}
    for r in cmi.itertuples(index=False):
        out[edge_key(r.root_pos, r.source, r.target)] = clean_label(getattr(r, "cmi_e_edge_label", ""))
    return out


def node_event_map(out_root_: Path) -> dict[int, list[str]]:
    table = read_csv(out_root_ / "02_tree_tree_interactions" / "tables" / "GSE245582_all_true_interaction_event_manifest_v1.csv")
    out: dict[int, list[str]] = {}
    if table.empty:
        return out
    for r in table.itertuples(index=False):
        node = parse_int(getattr(r, "node_id", np.nan))
        if node is not None:
            out.setdefault(node, []).append(str(getattr(r, "event_id")))
    return out


def root_nodes_from_edges(edges: pd.DataFrame) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for r in edges.itertuples(index=False):
        out.setdefault(int(r.root_pos), set()).update([int(r.source), int(r.target)])
    return out


def build_branch_sequences(project_root: Path, final_root: Path, out_root_: Path) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    rd = run_dir(final_root, DATASET)
    edge_source = "final_selected_backbone_tree_edges.csv"
    edges = standardize_edges(read_csv(rd / edge_source))
    if edges.empty:
        edge_source = "final_selected_tree_edges.csv"
        edges = standardize_edges(read_csv(rd / edge_source))
    if edges.empty:
        raise FileNotFoundError("No final selected tree edges available for final trajectory explanation")
    pt, pt_source = load_final_pseudotime(rd)
    ptn = normalize_pt(pt)
    pt_map = {(int(r.root_pos), int(r.node_id)): float(r.pseudotime01) for r in ptn.itertuples(index=False)}
    phase_map = {(int(r.root_pos), int(r.node_id)): str(r.phase) for r in ptn.itertuples(index=False)}
    ann = load_v63_labels(project_root, DATASET)
    ann_map = label_map(ann)
    cmi_map = cmi_label_by_edge(rd)
    events = node_event_map(out_root_)
    branches = read_csv(rd / "final_branch_segments.csv")
    root_nodes = root_nodes_from_edges(edges)
    node_root_count = Counter()
    for nodes in root_nodes.values():
        for n in nodes:
            node_root_count[n] += 1

    rows = []
    if branches.empty:
        branches = pd.DataFrame(
            [
                {"root_pos": rp, "segment_label": f"root{rp}_all", "node_ids": ";".join(map(str, sorted(nodes)))}
                for rp, nodes in root_nodes.items()
            ]
        )
    for r in branches.itertuples(index=False):
        rp = int(getattr(r, "root_pos"))
        raw_nodes = str(getattr(r, "node_ids", ""))
        nodes = [parse_int(x) for x in raw_nodes.split(";")]
        nodes = [int(x) for x in nodes if x is not None]
        if not nodes:
            continue
        labels = [label_for(ann_map, n) for n in nodes]
        majors = [major_for(ann_map, n) for n in nodes]
        pts = [pt_map.get((rp, n), np.nan) for n in nodes]
        shared = [n for n in nodes if node_root_count[n] > 1]
        event_ids = sorted({eid for n in nodes for eid in events.get(n, [])})
        cmi_labels = []
        for s, t in zip(nodes[:-1], nodes[1:]):
            lab = cmi_map.get(edge_key(rp, s, t), "")
            if lab:
                cmi_labels.append(lab)
        major_counts = Counter([m for m in majors if m])
        rows.append(
            {
                "root_pos": rp,
                "branch_id": clean_label(getattr(r, "segment_label", f"root{rp}_branch{len(rows)}")),
                "ordered_node_ids": ";".join(map(str, nodes)),
                "ordered_display_labels": " -> ".join(labels),
                "ordered_major_labels": " -> ".join(majors),
                "ordered_pseudotime01": ";".join("" if not np.isfinite(x) else f"{x:.4f}" for x in pts),
                "shared_nodes": ";".join(map(str, shared)),
                "interaction_event_ids": ";".join(event_ids),
                "important_cmi_e_evidence": ";".join([f"{k}:{v}" for k, v in Counter(cmi_labels).most_common(4)]),
                "terminal_node": nodes[-1],
                "terminal_display_label": labels[-1] if labels else "",
                "biological_process_interpretation": process_class(major_counts),
                "label_version": LABEL_VERSION,
            }
        )
    branch_table = pd.DataFrame(rows)
    branch_table.to_csv(out_root_ / "04_final_trajectory_biology" / "tables" / "GSE245582_final_branch_biological_sequences_v1.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for rp, nodes in sorted(root_nodes.items()):
        majors = [major_for(ann_map, n) for n in nodes]
        labels = [label_for(ann_map, n) for n in nodes]
        major_counts = Counter([m for m in majors if m])
        phase_labels = {}
        for phase in ["early", "middle", "late"]:
            ns = [n for n in nodes if phase_map.get((rp, n)) == phase]
            ranked = sorted(ns, key=lambda n: (pt_map.get((rp, n), np.nan), n))
            phase_labels[phase] = " | ".join([f"N{n} {label_for(ann_map, n)}" for n in ranked[:5]])
        root_event_ids = sorted({eid for n in nodes for eid in events.get(n, [])})
        edge_sub = edges[edges["root_pos"] == rp]
        cmi_labels = [cmi_map.get(edge_key(rp, x.source, x.target), "") for x in edge_sub.itertuples(index=False)]
        cmi_counts = Counter([x for x in cmi_labels if x])
        summary_rows.append(
            {
                "dataset": DATASET,
                "root_pos": rp,
                "n_nodes": len(nodes),
                "n_edges": len(edge_sub),
                "major_label_counts": "; ".join([f"{k}:{v}" for k, v in major_counts.most_common()]),
                "process_class": process_class(major_counts),
                "early_phase_representative_labels": phase_labels.get("early", ""),
                "middle_phase_representative_labels": phase_labels.get("middle", ""),
                "late_phase_representative_labels": phase_labels.get("late", ""),
                "terminal_labels": " | ".join(sorted(set(labels))[:12]),
                "shared_node_count": sum(1 for n in nodes if node_root_count[n] > 1),
                "interaction_event_ids": ";".join(root_event_ids),
                "cmi_e_label_counts": "; ".join([f"{k}:{v}" for k, v in cmi_counts.most_common()]),
                "edge_source": edge_source,
                "pseudotime_source": pt_source,
                "label_version": LABEL_VERSION,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_root_ / "04_final_trajectory_biology" / "tables" / "GSE245582_final_trajectory_biological_summary_v1.csv", index=False, encoding="utf-8-sig")
    return branch_table, summary, edge_source, pt_source


def copy_final_figures(out_root_: Path) -> int:
    src_dir = out_root_ / "04_final_trajectory_biology" / "figures" / "backbone_v7_2" / DATASET / "trajectory_per_root"
    count = 0
    for png in sorted(src_dir.glob(f"{DATASET}_root_R*_biological_story_v7_2.png")):
        root = png.stem.split("_root_R", 1)[1].split("_", 1)[0]
        for ext in [".png", ".pdf", ".svg"]:
            src = png.with_suffix(ext)
            if not src.is_file():
                continue
            dst = out_root_ / "04_final_trajectory_biology" / "figures" / f"{DATASET}_final_tree_R{root}_biological_explanation_v1{ext}"
            shutil.copy2(src, dst)
        count += 1
    return count


def write_root_reports(out_root_: Path, branch_table: pd.DataFrame, summary: pd.DataFrame) -> None:
    for r in summary.itertuples(index=False):
        rp = int(r.root_pos)
        sub = branch_table[branch_table["root_pos"] == rp]
        lines = [
            f"# GSE245582 final tree R{rp}",
            "",
            "# Topology and label source",
            f"Final tree source: `{r.edge_source}`. Biological labels are v6.3 `display_label` values.",
            "",
            "# Phase-resolved biological meaning",
            f"Early: {r.early_phase_representative_labels or 'not resolved'}",
            f"Middle: {r.middle_phase_representative_labels or 'not resolved'}",
            f"Late: {r.late_phase_representative_labels or 'not resolved'}",
            "",
            "# Branch sequence evidence",
        ]
        for b in sub.itertuples(index=False):
            lines.append(f"- {b.branch_id}: {b.ordered_display_labels}; CMI-E={b.important_cmi_e_evidence or 'none'}; TRUE interactions={b.interaction_event_ids or 'none'}.")
        lines.extend(
            [
                "",
                "# Biological interpretation",
                f"Process class: {r.process_class}. Major labels: {r.major_label_counts}.",
                "",
                "# Caveat",
                "This is a post-soft model explanation using frozen final topology, CMI-E evidence, tree-tree interaction calls and v6.3 labels. It is not experimental proof of causality.",
            ]
        )
        write_md(out_root_ / "04_final_trajectory_biology" / "reports" / f"GSE245582_final_tree_R{rp}_biological_interpretation_v1.md", "\n".join(lines))


def main() -> None:
    parser = common_parser("GSE245582 final trajectory biological explanation")
    args = parser.parse_args()
    if args.dataset != DATASET:
        raise SystemExit("Only GSE245582 is allowed.")
    project_root = normalize_path(args.project_root, "project")
    final_root = normalize_path(args.final_root, "final")
    out_root_ = output_root(project_root)
    ensure_structure(out_root_)
    ann = load_v63_labels(project_root, DATASET)
    ann_map = label_map(ann)
    manifest = run_backbone(project_root, final_root, out_root_, ann_map)
    branch_table, summary, edge_source, pt_source = build_branch_sequences(project_root, final_root, out_root_)
    n_fig = copy_final_figures(out_root_)
    write_root_reports(out_root_, branch_table, summary)
    print(f"[FINAL TRAJECTORY] edge_source={edge_source}")
    print(f"[FINAL TRAJECTORY] pseudotime_source={pt_source}")
    print(f"[FINAL TRAJECTORY] roots={int(len(summary))} final_tree_figures={n_fig}")


if __name__ == "__main__":
    main()
