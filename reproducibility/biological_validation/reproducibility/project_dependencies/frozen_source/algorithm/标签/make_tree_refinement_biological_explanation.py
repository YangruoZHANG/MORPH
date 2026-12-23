#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Biological explanation for interaction-guided tree refinement in GSE245582."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGORITHM_ROOT = Path(__file__).resolve().parents[1]
for p in [ALGORITHM_ROOT, ALGORITHM_ROOT / "建树", ALGORITHM_ROOT / "可视化", ALGORITHM_ROOT / "标签"]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import tree_refinement_before_after as refviz
from postsoft_biological_explanation_utils import (
    DATASET,
    LABEL_VERSION,
    clean_label,
    common_parser,
    edge_key,
    ensure_structure,
    join_node_evidence,
    label_for,
    label_map,
    load_coordinates,
    load_final_pseudotime,
    load_v63_labels,
    normalize_path,
    output_root,
    read_csv,
    run_dir,
    save_fig_all,
    standardize_edges,
    write_md,
)


def patch_refinement_saver() -> None:
    def save_fig(fig: plt.Figure, out_base: Path, dpi: int):
        save_fig_all(fig, out_base, dpi=dpi)

    refviz.base.save_fig = save_fig


def run_backbone(project_root: Path, final_root: Path, out_root_: Path) -> Path:
    patch_refinement_saver()
    rd = run_dir(final_root, DATASET)
    pre = standardize_edges(read_csv(rd / "progression_backbone_tree_edges.csv"))
    final = standardize_edges(read_csv(rd / "final_selected_backbone_tree_edges.csv"))
    coords, coord_source = load_coordinates(project_root, final_root, DATASET)
    coord_map = {int(r.node_id): (float(r.x), float(r.y)) for r in coords.itertuples(index=False)}
    ann = load_v63_labels(project_root, DATASET)
    ann_map = label_map(ann)
    outdir = out_root_ / "03_tree_refinement" / "figures" / "backbone_v6_2" / DATASET
    outdir.mkdir(parents=True, exist_ok=True)

    def draw_panel(ax, edges: pd.DataFrame, title: str) -> None:
        ax.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        if coord_map:
            xy = np.asarray(list(coord_map.values()), dtype=float)
            ax.scatter(xy[:, 0], xy[:, 1], s=8, c="#DDE3EA", alpha=0.85, linewidths=0, zorder=0)
        for r in edges.itertuples(index=False):
            s, t = int(r.source), int(r.target)
            if s not in coord_map or t not in coord_map:
                continue
            xs = [coord_map[s][0], coord_map[t][0]]
            ys = [coord_map[s][1], coord_map[t][1]]
            colors = ["#D1495B", "#2E5EAA", "#3E8E68", "#8A5FA2", "#D9843B", "#3C8FA8"]
            ax.plot(xs, ys, color=colors[int(r.root_pos) % len(colors)], lw=1.2, alpha=0.78, zorder=2)
        nodes = sorted(set(edges["source"].tolist()) | set(edges["target"].tolist())) if not edges.empty else []
        for node in nodes[:16]:
            if node not in coord_map:
                continue
            ax.text(coord_map[node][0], coord_map[node][1], f"N{node}\n{label_for(ann_map, node)}", fontsize=4.8, color="#1A1D21", ha="center", va="center", zorder=3)
        ax.set_title(title, loc="left", fontsize=10.0, weight="bold")
        for spine in ax.spines.values():
            spine.set_color("#D3D8DE")
            spine.set_linewidth(0.8)

    fig = plt.figure(figsize=(13.2, 6.4), facecolor="white")
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    draw_panel(ax1, pre, "A  Pre-refinement progression backbone")
    draw_panel(ax2, final, "B  Final selected backbone")
    fig.suptitle("GSE245582: interaction-guided refinement before/after", fontsize=13.0, weight="semibold")
    fig.text(0.012, 0.012, f"Coordinates: {coord_source}. Labels: v6.3 display_label. Accepted refinement source: tree_refinement_before_after.py.", fontsize=6.5, color="#5E6670")
    save_fig_all(fig, outdir / "GSE245582_refinement_before_after_v6_2", dpi=300)
    return outdir


def load_cmi_map(rd: Path) -> dict[tuple[int, int, int], dict]:
    cmi = standardize_edges(read_csv(rd / "cmi_e_edge_evidence.csv"))
    out = {}
    for r in cmi.itertuples(index=False):
        out[edge_key(r.root_pos, r.source, r.target)] = r._asdict()
    return out


def event_maps(out_root_: Path) -> tuple[dict[int, list[str]], dict[int, list[str]], dict[int, list[str]]]:
    maps = {"collision": {}, "promotion": {}, "inhibition": {}}
    table = read_csv(out_root_ / "02_tree_tree_interactions" / "tables" / "GSE245582_all_true_interaction_event_manifest_v1.csv")
    if table.empty:
        return {}, {}, {}
    for r in table.itertuples(index=False):
        node = int(r.node_id) if pd.notna(r.node_id) else -1
        maps[r.event_type].setdefault(node, []).append(str(r.event_id))
    return maps["collision"], maps["promotion"], maps["inhibition"]


def build_audit(project_root: Path, final_root: Path, out_root_: Path) -> tuple[pd.DataFrame, str, str, str]:
    rd = run_dir(final_root, DATASET)
    pre_source = "progression_backbone_tree_edges.csv"
    final_source = "final_selected_backbone_tree_edges.csv"
    pre = standardize_edges(read_csv(rd / pre_source))
    final = standardize_edges(read_csv(rd / final_source))
    if pre.empty:
        pre_source = "progression_tree_edges.csv"
        pre = standardize_edges(read_csv(rd / pre_source))
    if final.empty:
        final_source = "final_selected_tree_edges.csv"
        final = standardize_edges(read_csv(rd / final_source))
    if final.empty:
        raise FileNotFoundError("final selected tree cannot be identified")
    ann = load_v63_labels(project_root, DATASET)
    ann_map = label_map(ann)
    cmi_map = load_cmi_map(rd)
    pt, pt_source = load_final_pseudotime(rd)
    pt_map = {(int(r.root_pos), int(r.node_id)): float(r.pseudotime) for r in pt.itertuples(index=False)}
    col_map, pro_map, inh_map = event_maps(out_root_)
    pre_keys = {edge_key(r.root_pos, r.source, r.target): r._asdict() for r in pre.itertuples(index=False)}
    final_keys = {edge_key(r.root_pos, r.source, r.target): r._asdict() for r in final.itertuples(index=False)}
    rows = []
    for key in sorted(set(pre_keys) | set(final_keys)):
        rp, s, t = key
        src = final_keys.get(key, pre_keys.get(key, {}))
        cmi = cmi_map.get(key, {})
        ps = pt_map.get((rp, s), np.nan)
        ptv = pt_map.get((rp, t), np.nan)
        delta = ptv - ps if pd.notna(ps) and pd.notna(ptv) else np.nan
        rows.append(
            {
                "root_pos": rp,
                "source": s,
                "target": t,
                "source_display_label": label_for(ann_map, s),
                "target_display_label": label_for(ann_map, t),
                "source_major_label": clean_label(ann_map.get(s, {}).get("major_label", "")),
                "target_major_label": clean_label(ann_map.get(t, {}).get("major_label", "")),
                "source_annotation_mode": clean_label(ann_map.get(s, {}).get("annotation_mode", "")),
                "target_annotation_mode": clean_label(ann_map.get(t, {}).get("annotation_mode", "")),
                "source_detailed_confidence": clean_label(ann_map.get(s, {}).get("detailed_confidence", "")),
                "target_detailed_confidence": clean_label(ann_map.get(t, {}).get("detailed_confidence", "")),
                "edge_change": "kept" if key in pre_keys and key in final_keys else ("added" if key in final_keys else "removed"),
                "pre_refinement_present": key in pre_keys,
                "final_present": key in final_keys,
                "cmi_raw": cmi.get("cmi_raw", np.nan),
                "cmi_env": cmi.get("cmi_env", np.nan),
                "cmi_env_drop": cmi.get("cmi_env_drop", np.nan),
                "cmi_env_trust": cmi.get("cmi_env_trust", np.nan),
                "cmi_env_conflict": cmi.get("cmi_env_conflict", np.nan),
                "cmi_e_edge_label": clean_label(cmi.get("cmi_e_edge_label", "")),
                "collision_TRUE_event_ids": ";".join(sorted(set(col_map.get(s, []) + col_map.get(t, [])))),
                "promotion_TRUE_event_ids": ";".join(sorted(set(pro_map.get(s, []) + pro_map.get(t, [])))),
                "inhibition_TRUE_event_ids": ";".join(sorted(set(inh_map.get(s, []) + inh_map.get(t, [])))),
                "interaction_modifier": clean_label(src.get("modifier_reason", src.get("modifier_type", ""))),
                "progression_consistency": clean_label(src.get("direction", src.get("progression_source", ""))),
                "pseudotime_delta": delta,
                "direction_monotone": bool(delta >= 0) if pd.notna(delta) else "",
                "biological_interpretation": f"The complete final refinement framework classified N{s} {label_for(ann_map, s)} -> N{t} {label_for(ann_map, t)} as {('kept' if key in pre_keys and key in final_keys else ('added' if key in final_keys else 'removed'))} in the presence of stored progression, CMI-E and interaction evidence.",
                "label_version": LABEL_VERSION,
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(out_root_ / "03_tree_refinement" / "tables" / "GSE245582_refinement_change_biological_audit_v1.csv", index=False, encoding="utf-8-sig")
    return audit, pre_source, final_source, pt_source


def write_report(out_root_: Path, audit: pd.DataFrame, pre_source: str, final_source: str) -> None:
    important = audit.sort_values(["edge_change", "root_pos"]).head(30)
    lines = [
        "# Pre-refinement tree",
        f"Pre-refinement source: `{pre_source}`.",
        "",
        "# CMI-E evidence",
        f"CMI-E labels among audited edges: {audit['cmi_e_edge_label'].value_counts().to_dict()}.",
        "",
        "# Tree-tree interactions",
        "TRUE collision, promotion and inhibition IDs are attached only when the edge endpoint nodes overlap the TRUE-event manifest.",
        "",
        "# Added edges",
    ]
    for kind in ["added", "removed", "kept"]:
        if kind != "added":
            lines.extend(["", f"# {kind.title()} important edges"])
        sub = audit[audit["edge_change"] == kind].head(20)
        if sub.empty:
            lines.append(f"No {kind} edges in the selected pre/final topology comparison.")
        for r in sub.itertuples(index=False):
            lines.append(f"- R{r.root_pos} N{r.source} {r.source_display_label} -> N{r.target} {r.target_display_label}; CMI-E={r.cmi_e_edge_label or 'NA'}; collision={r.collision_TRUE_event_ids or 'none'}; promotion={r.promotion_TRUE_event_ids or 'none'}; inhibition={r.inhibition_TRUE_event_ids or 'none'}.")
    lines.extend(["", "# Why the final tree is more interpretable", "The complete final refinement framework retained, removed, or added edges in the presence of progression consistency, CMI-E evidence, interaction modifiers, direction guard, stability penalty and conservative acceptance. No single CMI-E or collision event is described as a sole causal explanation."])
    write_md(out_root_ / "03_tree_refinement" / "reports" / "GSE245582_refinement_change_biological_explanation_v1.md", "\n".join(lines))


def main() -> None:
    parser = common_parser("GSE245582 tree refinement biological explanation")
    args = parser.parse_args()
    if args.dataset != DATASET:
        raise SystemExit("Only GSE245582 is allowed.")
    project_root = normalize_path(args.project_root, "project")
    final_root = normalize_path(args.final_root, "final")
    out_root_ = output_root(project_root)
    ensure_structure(out_root_)
    backbone_dir = run_backbone(project_root, final_root, out_root_)
    audit, pre_source, final_source, pt_source = build_audit(project_root, final_root, out_root_)
    write_report(out_root_, audit, pre_source, final_source)
    pd.DataFrame([{"backbone": "tree_refinement_before_after.py", "backbone_output_dir": str(backbone_dir), "pre_refinement_tree_source": pre_source, "final_tree_source": final_source, "pseudotime_source": pt_source, "label_version": LABEL_VERSION}]).to_csv(out_root_ / "03_tree_refinement" / "tables" / "GSE245582_refinement_backbone_source_v1.csv", index=False, encoding="utf-8-sig")
    print(f"[REFINEMENT] pre_refinement_tree_source={pre_source}")
    print(f"[REFINEMENT] final_tree_source={final_source}")
    print(f"[REFINEMENT] pseudotime_source={pt_source}")


if __name__ == "__main__":
    main()
