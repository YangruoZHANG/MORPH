#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""All-TRUE tree-tree interaction biological labels for GSE245582.

Uses make_tree_tree_interaction_visualization.py plotting functions for
global and local event panels. The v12 representative selector is not used as
the final event set.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parents[1]
for p in [ALGORITHM_ROOT, ALGORITHM_ROOT / "建树", ALGORITHM_ROOT / "可视化", ALGORITHM_ROOT / "标签"]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_tree_tree_interaction_visualization as inter
from postsoft_biological_explanation_utils import (
    DATASET,
    EVENT_COLORS,
    LABEL_COLUMN,
    LABEL_VERSION,
    add_label,
    clean_label,
    common_parser,
    ensure_structure,
    join_node_evidence,
    label_for,
    label_map,
    load_coordinates,
    load_v63_labels,
    normalize_path,
    output_root,
    parse_int,
    read_csv,
    run_dir,
    save_fig_all,
    write_md,
)


def patch_inter_saver() -> None:
    def save_single_panel(fig_path_stem: Path, fig: plt.Figure, dpi: int) -> None:
        save_fig_all(fig, fig_path_stem, dpi=dpi)

    inter.save_single_panel = save_single_panel


def make_args(project_root: Path, final_root: Path, out_root_: Path) -> argparse.Namespace:
    return argparse.Namespace(
        project_root=project_root,
        final_root=final_root,
        datasets=[DATASET],
        out_root=out_root_ / "02_tree_tree_interactions" / "global" / "backbone_v12",
        dense_root="data/raw_cell_dense_embedding_bundle",
        cluster_n_clusters="auto",
        cluster_min_clusters=14,
        cluster_max_clusters=35,
        random_state=20260709,
        dpi=300,
        max_events=3,
        max_events_per_kind=1,
        min_event_score=0.15,
        min_event_distance_frac=0.065,
        zoom_frac=0.16,
        max_global_tree_edges_per_root=0,
        max_global_event_edges=160,
        max_zoom_tree_edges=120,
    )


def setup_context(project_root: Path, final_root: Path, out_root_: Path) -> tuple[argparse.Namespace, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, np.ndarray, pd.DataFrame]:
    args = make_args(project_root, final_root, out_root_)
    args.out_root.mkdir(parents=True, exist_ok=True)
    run_dir_ = run_dir(final_root, DATASET)
    tree_edges, tree_source = inter.load_tree_edges(run_dir_)
    candidate_context_edges, candidate_context_source = inter.load_candidate_context_edges(project_root, DATASET)
    plot_tree_edges = candidate_context_edges if not candidate_context_edges.empty else tree_edges
    node_scores, node_source = inter.load_node_scores(run_dir_)
    collision_decisions, collision_source = inter.load_collision_decisions(run_dir_)
    edge_mod, edge_source = inter.load_edge_modifiers(run_dir_)
    pair_rel, pair_source = inter.load_pair_relations(run_dir_)
    roots_meta = inter.load_roots_meta(run_dir_, plot_tree_edges, tree_edges, node_scores, collision_decisions, edge_mod, pair_rel)
    coord_df, coord_source = load_coordinates(project_root, final_root, DATASET)
    n_meta = int(coord_df["node_id"].max()) + 1
    meta_coords = np.full((n_meta, 2), np.nan, dtype=float)
    for r in coord_df.itertuples(index=False):
        meta_coords[int(r.node_id), 0] = float(r.x)
        meta_coords[int(r.node_id), 1] = float(r.y)
    valid = np.isfinite(meta_coords).all(axis=1)
    projection = {
        "coords": meta_coords[valid],
        "labels": np.zeros(int(valid.sum()), dtype=int),
        "_cluster_colors": ["#DDE3EA"],
        "source": coord_source,
    }
    soft_A, soft_cols = inter.load_soft_membership(run_dir_, len(meta_coords))
    primary = np.argmax(soft_A, axis=1) if soft_A is not None else None
    return args, plot_tree_edges, roots_meta, collision_decisions, projection, meta_coords, pd.DataFrame({"primary": primary}) if primary is not None else pd.DataFrame()


def true_event_records(project_root: Path, final_root: Path, meta_coords: np.ndarray, primary: np.ndarray | None, ann_map: dict[int, dict]) -> tuple[pd.DataFrame, list[dict]]:
    rd = run_dir(final_root, DATASET)
    rows = []
    events = []

    collision = read_csv(rd / "collision_decision_v2.csv")
    if not collision.empty and "collision_decision" in collision.columns:
        true_collision = collision[collision["collision_decision"].astype(str).str.lower().ne("weak_shared")].copy()
        for idx, row in true_collision.reset_index(drop=True).iterrows():
            score = pd.to_numeric(pd.Series([row.get("collision_decision_confidence", row.get("collision_score_v2", np.nan))]), errors="coerce").iloc[0]
            ev = inter.row_to_event(row, "collision", float(score) if pd.notna(score) else 0.0, "collision_decision_v2.csv", meta_coords, primary)
            if ev is None:
                continue
            event_id = f"collision_{len([x for x in rows if x['event_type']=='collision']) + 1:04d}"
            ev.update({"event_id": event_id, "event_rank": len(events) + 1, "event_code": event_id, "panel_label": event_id, "event_level": "node_decision"})
            node = parse_int(row.get("node_id"))
            table_row = {
                "event_id": event_id,
                "event_type": "collision",
                "truth_source_table": "collision_decision_v2.csv",
                "truth_source_column": "collision_decision",
                "truth_value": clean_label(row.get("collision_decision")),
                "tree_k": row.get("tree_k", np.nan),
                "tree_l": row.get("tree_l", np.nan),
                "node_id": node,
                "score": score,
                "collision_score": row.get("collision_score_v2", row.get("collision_decision_confidence", np.nan)),
                "promotion_score": row.get("promotion_score_v2", np.nan),
                "inhibition_score": row.get("inhibition_score_v2", np.nan),
                "display_label": label_for(ann_map, node),
                "major_label": clean_label(ann_map.get(int(node), {}).get("major_label", "")) if node is not None else "",
                "label_version": LABEL_VERSION,
            }
            table_row.update(join_node_evidence("node", node, ann_map))
            rows.append(table_row)
            events.append(ev)

    promotion = read_csv(rd / "promotion_scores.csv")
    if not promotion.empty and "passes_threshold" in promotion.columns:
        true_promo = promotion[promotion["passes_threshold"].astype(str).str.lower().eq("true")].copy()
        for idx, row in true_promo.reset_index(drop=True).iterrows():
            score = pd.to_numeric(pd.Series([row.get("promotion_score", np.nan)]), errors="coerce").iloc[0]
            ev = inter.row_to_event(row, "promotion", float(score) if pd.notna(score) else 0.0, "promotion_scores.csv", meta_coords, primary)
            if ev is None:
                continue
            event_id = f"promotion_{len([x for x in rows if x['event_type']=='promotion']) + 1:04d}"
            ev.update({"event_id": event_id, "event_rank": len(events) + 1, "event_code": event_id, "panel_label": event_id, "event_level": "node"})
            node = parse_int(row.get("node_id"))
            table_row = {
                "event_id": event_id,
                "event_type": "promotion",
                "truth_source_table": "promotion_scores.csv",
                "truth_source_column": "passes_threshold",
                "truth_value": row.get("passes_threshold"),
                "tree_k": row.get("tree_k", np.nan),
                "tree_l": row.get("tree_l", np.nan),
                "node_id": node,
                "score": score,
                "collision_score": np.nan,
                "promotion_score": row.get("promotion_score", np.nan),
                "inhibition_score": np.nan,
                "display_label": label_for(ann_map, node),
                "major_label": clean_label(ann_map.get(int(node), {}).get("major_label", "")) if node is not None else "",
                "label_version": LABEL_VERSION,
            }
            table_row.update(join_node_evidence("node", node, ann_map))
            rows.append(table_row)
            events.append(ev)

    inhibition = read_csv(rd / "inhibition_scores.csv")
    if not inhibition.empty and "passes_threshold" in inhibition.columns:
        true_inhib = inhibition[inhibition["passes_threshold"].astype(str).str.lower().eq("true")].copy()
        for idx, row in true_inhib.reset_index(drop=True).iterrows():
            score = pd.to_numeric(pd.Series([row.get("inhibition_score", np.nan)]), errors="coerce").iloc[0]
            ev = inter.row_to_event(row, "inhibition", float(score) if pd.notna(score) else 0.0, "inhibition_scores.csv", meta_coords, primary)
            if ev is None:
                continue
            event_id = f"inhibition_{len([x for x in rows if x['event_type']=='inhibition']) + 1:04d}"
            ev.update({"event_id": event_id, "event_rank": len(events) + 1, "event_code": event_id, "panel_label": event_id, "event_level": "node"})
            node = parse_int(row.get("node_id"))
            table_row = {
                "event_id": event_id,
                "event_type": "inhibition",
                "truth_source_table": "inhibition_scores.csv",
                "truth_source_column": "passes_threshold",
                "truth_value": row.get("passes_threshold"),
                "tree_k": row.get("target_tree", np.nan),
                "tree_l": row.get("inhibiting_tree", np.nan),
                "node_id": node,
                "score": score,
                "collision_score": np.nan,
                "promotion_score": np.nan,
                "inhibition_score": row.get("inhibition_score", np.nan),
                "display_label": label_for(ann_map, node),
                "major_label": clean_label(ann_map.get(int(node), {}).get("major_label", "")) if node is not None else "",
                "label_version": LABEL_VERSION,
            }
            table_row.update(join_node_evidence("node", node, ann_map))
            rows.append(table_row)
            events.append(ev)

    manifest = pd.DataFrame(rows)
    return manifest, events


def draw_global(out_root_: Path, args: argparse.Namespace, projection: dict, meta_coords: np.ndarray, roots_meta: pd.DataFrame, tree_edges: pd.DataFrame, events: list[dict]) -> None:
    fig = plt.figure(figsize=(8.4, 6.8), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    inter.plot_global_event_map(ax, projection, meta_coords, roots_meta, tree_edges, events, args)
    ax.set_title("GSE245582: all TRUE tree-tree interaction relations", loc="left", pad=7)
    save_fig_all(fig, out_root_ / "02_tree_tree_interactions" / "global" / "GSE245582_all_true_interaction_global_overview_v1", dpi=300)


def draw_event_figures(out_root_: Path, args: argparse.Namespace, projection: dict, meta_coords: np.ndarray, roots_meta: pd.DataFrame, tree_edges: pd.DataFrame, events: list[dict], manifest: pd.DataFrame, ann_map: dict[int, dict]) -> None:
    by_id = {str(r.event_id): r for r in manifest.itertuples(index=False)}
    for ev in events:
        event_id = ev["event_id"]
        event_type = ev["kind"]
        row = by_id[event_id]
        fig = plt.figure(figsize=(7.2, 5.8), facecolor="white")
        ax = fig.add_subplot(1, 1, 1)
        inter.plot_event_zoom(ax, ev, projection, meta_coords, roots_meta, tree_edges, args)
        node = parse_int(getattr(row, "node_id", np.nan))
        if node is not None and 0 <= node < len(meta_coords) and np.isfinite(meta_coords[node]).all():
            add_label(ax, (float(meta_coords[node, 0]), float(meta_coords[node, 1])), f"N{node}\n{label_for(ann_map, node)}", 0, EVENT_COLORS.get(event_type, "#222222"))
        stem = out_root_ / "02_tree_tree_interactions" / event_type / "figures" / f"GSE245582_{event_type}_{event_id}_v1"
        save_fig_all(fig, stem, dpi=300)
        write_md(
            out_root_ / "02_tree_tree_interactions" / event_type / "reports" / f"GSE245582_{event_type}_{event_id}_interpretation_v1.md",
            f"""
            # {event_type.title()} TRUE relation {event_id}

            TRUE source table: {getattr(row, 'truth_source_table')}

            TRUE source column: {getattr(row, 'truth_source_column')}

            TRUE value: {getattr(row, 'truth_value')}

            Node: N{node}

            Detailed v6.3 label: {getattr(row, 'display_label')}

            Major compartment: {getattr(row, 'major_label')}

            Interpretation: this is a frozen model-inferred {event_type} tree-tree interaction relation. It is not interpreted as experimentally validated biochemical causality.
            """,
        )


def write_reports(out_root_: Path, manifest: pd.DataFrame) -> None:
    lines = ["# Overview", ""]
    for event_type in ["collision", "promotion", "inhibition"]:
        sub = manifest[manifest["event_type"] == event_type] if not manifest.empty else pd.DataFrame()
        lines.append(f"{event_type} TRUE count: {len(sub)}")
    for event_type in ["collision", "promotion", "inhibition"]:
        lines.extend(["", f"# {event_type.title()}"])
        sub = manifest[manifest["event_type"] == event_type] if not manifest.empty else pd.DataFrame()
        if sub.empty:
            lines.append(f"No {event_type} TRUE relation is present in the corrected frozen source table.")
        for r in sub.itertuples(index=False):
            lines.append(f"- {r.event_id}: N{int(r.node_id)} {r.display_label}; truth={r.truth_value}; score={r.score}.")
    lines.extend(["", "# Biological interpretation", "TRUE relations are interpreted as model-inferred tree-tree interaction associations. Complete labels come from v6.3 display_label."])
    write_md(out_root_ / "02_tree_tree_interactions" / "reports" / "GSE245582_all_true_tree_tree_interaction_biological_explanation_v1.md", "\n".join(lines))


def main() -> None:
    parser = common_parser("GSE245582 all-TRUE tree-tree interaction biological labels")
    args_in = parser.parse_args()
    if args_in.dataset != DATASET:
        raise SystemExit("Only GSE245582 is allowed.")
    project_root = normalize_path(args_in.project_root, "project")
    final_root = normalize_path(args_in.final_root, "final")
    out_root_ = output_root(project_root)
    ensure_structure(out_root_)
    patch_inter_saver()

    ann = load_v63_labels(project_root, DATASET)
    ann_map = label_map(ann)
    args, tree_edges, roots_meta, collision_decisions, projection, meta_coords, primary_df = setup_context(project_root, final_root, out_root_)
    primary = primary_df["primary"].to_numpy(int) if not primary_df.empty else None

    manifest, events = true_event_records(project_root, final_root, meta_coords, primary, ann_map)
    table_dir = out_root_ / "02_tree_tree_interactions" / "tables"
    manifest.to_csv(table_dir / "GSE245582_all_true_interaction_event_manifest_v1.csv", index=False, encoding="utf-8-sig")
    for event_type in ["collision", "promotion", "inhibition"]:
        sub = manifest[manifest["event_type"] == event_type] if not manifest.empty else pd.DataFrame()
        sub.to_csv(table_dir / f"GSE245582_{event_type}_TRUE_relations_v1.csv", index=False, encoding="utf-8-sig")

    print("[INTERACTION TRUE COUNTS]")
    print(f"collision_TRUE = {int((manifest['event_type'] == 'collision').sum()) if not manifest.empty else 0}")
    print(f"promotion_TRUE = {int((manifest['event_type'] == 'promotion').sum()) if not manifest.empty else 0}")
    print(f"inhibition_TRUE = {int((manifest['event_type'] == 'inhibition').sum()) if not manifest.empty else 0}")

    draw_global(out_root_, args, projection, meta_coords, roots_meta, tree_edges, events)
    draw_event_figures(out_root_, args, projection, meta_coords, roots_meta, tree_edges, events, manifest, ann_map)
    write_reports(out_root_, manifest)

    print("[GENERATED EVENT FIGURE COUNTS]")
    for event_type in ["collision", "promotion", "inhibition"]:
        fig_dir = out_root_ / "02_tree_tree_interactions" / event_type / "figures"
        print(f"{event_type}_png = {len(list(fig_dir.glob('*.png')))}")
        print(f"{event_type}_pdf = {len(list(fig_dir.glob('*.pdf')))}")
        print(f"{event_type}_svg = {len(list(fig_dir.glob('*.svg')))}")


if __name__ == "__main__":
    main()
