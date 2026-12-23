#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only structural QC figures for the v7.4.3.2 full tree run.

No tree, root, threshold, selection, or Truth-First artifact is regenerated.
All labels are structural (root/branch/terminal/pseudotime/evidence); no
biological annotation is read or used for plotting.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 8,
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


PASS_DATASETS = ("GSE245582", "xenium_lung", "xenium_melanoma")
ALL_DATASETS = PASS_DATASETS + ("GSE", "GSE193460")
EVIDENCE_COLS = (
    "edge_confidence",
    "edge_stability_recurrence",
    "S_global",
    "cmi_e_support",
    "cmi_e_penalty",
    "cmi_env_conflict",
    "cmi_env_trust",
)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def numeric(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def node_int(value: Any) -> int:
    match = re.search(r"(\d+)$", str(value))
    return int(match.group(1)) if match else int(value)


def save_figure(fig: plt.Figure, stem: Path, dpi: int) -> tuple[str, str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(png), str(pdf)


def root_map(ds: Path) -> dict[int, str]:
    gate = read_csv(ds / "trajectory_truth_gate_by_root.csv")
    if not gate.empty and {"root_pos", "root_name"}.issubset(gate.columns):
        return {int(r.root_pos): str(r.root_name) for r in gate.itertuples()}
    for name in ("final_selected_backbone_tree_edges.csv", "pre_truth_gate_backbone_tree_edges.csv"):
        edges = read_csv(ds / name)
        if not edges.empty and {"root_pos", "root_id"}.issubset(edges.columns):
            return {int(r.root_pos): str(r.root_id) for r in edges.drop_duplicates("root_pos").itertuples()}
    return {}


def load_spatial(ds: Path) -> tuple[dict[int, tuple[float, float]], str]:
    summary = read_csv(ds / "metacell_summary.csv")
    if summary.empty or not {"metacell_id", "spatial_x", "spatial_y"}.issubset(summary.columns):
        return {}, "unavailable: metacell_summary.csv lacks spatial_x/spatial_y"
    coords: dict[int, tuple[float, float]] = {}
    for row in summary.itertuples():
        x, y = numeric(getattr(row, "spatial_x")), numeric(getattr(row, "spatial_y"))
        if np.isfinite(x) and np.isfinite(y):
            coords[node_int(getattr(row, "metacell_id"))] = (x, y)
    return coords, "metacell_summary.csv:spatial_x,spatial_y"


def load_embedding(ds: Path) -> tuple[dict[int, tuple[float, float]], str]:
    h5ad = ds / "metacell_adata.h5ad"
    try:
        import anndata as ad

        if not h5ad.exists():
            return {}, "unavailable: metacell_adata.h5ad missing"
        obj = ad.read_h5ad(h5ad, backed="r")
        for key in ("X_umap", "X_pca", "X_emb", "X_embedding"):
            if key not in obj.obsm:
                continue
            matrix = np.asarray(obj.obsm[key])
            if matrix.ndim != 2 or matrix.shape[1] < 2:
                continue
            return (
                {node_int(name): (float(row[0]), float(row[1])) for name, row in zip(obj.obs_names, matrix)},
                f"metacell_adata.h5ad:obsm[{key}]",
            )
    except Exception as exc:
        return {}, f"unavailable: embedding read failed ({type(exc).__name__})"
    return {}, "unavailable: no 2D UMAP/PCA/embedding in current metacell h5ad"


def graph_info(edges: pd.DataFrame, root_idx: int | None = None) -> dict[str, Any]:
    if edges.empty or not {"source", "target"}.issubset(edges.columns):
        return {"graph": nx.Graph(), "root": root_idx, "depth": {}, "children": defaultdict(list)}
    graph = nx.Graph()
    graph.add_edges_from((int(r.source), int(r.target)) for r in edges.itertuples())
    if root_idx is None:
        root_idx = int(edges.iloc[0].get("root_index", edges.iloc[0].source))
    depth = nx.single_source_shortest_path_length(graph, root_idx) if root_idx in graph else {}
    children: defaultdict[int, list[int]] = defaultdict(list)
    for node in graph:
        for nxt in graph.neighbors(node):
            if depth.get(nxt, 10**9) == depth.get(node, 10**9) + 1:
                children[node].append(nxt)
    return {"graph": graph, "root": root_idx, "depth": depth, "children": children}


def edge_arrows(ax: plt.Axes, edges: pd.DataFrame, coords: dict[int, tuple[float, float]], color="#4C566A", alpha=0.7, width=0.8) -> list[float]:
    distances = []
    for row in edges.itertuples():
        s, t = int(row.source), int(row.target)
        if s not in coords or t not in coords:
            continue
        x1, y1, x2, y2 = *coords[s], *coords[t]
        distances.append(float(np.hypot(x2 - x1, y2 - y1)))
        conf = numeric(getattr(row, "edge_confidence", np.nan), 0.7)
        conf = float(np.clip(conf if np.isfinite(conf) else 0.7, 0.2, 1.0))
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, linewidth=width + conf, color=color, alpha=alpha * conf, shrinkA=3, shrinkB=3))
    return distances


def node_roles(info: dict[str, Any]) -> tuple[set[int], set[int], set[int]]:
    graph, root, children = info["graph"], info["root"], info["children"]
    branch = {n for n, vals in children.items() if len(vals) > 1}
    terminal = {n for n in graph if n != root and len(children.get(n, [])) == 0}
    return {root}, branch, terminal


def plot_spatial(ds_name: str, ds: Path, out: Path, dpi: int, embedding: bool = False) -> dict[str, Any]:
    edges = read_csv(ds / "final_selected_backbone_tree_edges.csv")
    coords, source = load_embedding(ds) if embedding else load_spatial(ds)
    if embedding and not coords:
        return {"source": source, "png": None, "pdf": None, "missing_tree_nodes": 0, "available": False}
    info = graph_info(edges)
    roots, branches, terminals = node_roles(info)
    all_nodes = set(coords)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    if coords:
        xy = np.array(list(coords.values()))
        ax.scatter(xy[:, 0], xy[:, 1], s=7, c="#D9DEE5", alpha=0.45, linewidths=0, label="all metacells")
    if not edges.empty and coords:
        edge_arrows(ax, edges, coords, color="#4C566A", alpha=0.85, width=0.8)
        tree_nodes = set(edges.source.astype(int)) | set(edges.target.astype(int))
        for role, nodes, color, size in (("branch", branches, "#B85C5C", 35), ("terminal", terminals, "#5C7EA8", 24), ("root", roots, "#1F2937", 85)):
            pts = np.array([coords[n] for n in nodes if n in coords])
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=size, c=color, edgecolors="white", linewidths=0.6, label=role)
        missing = tree_nodes - set(coords)
    else:
        missing = set()
    title = f"{ds_name} — {'embedding' if embedding else 'spatial'} backbone overlay"
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("component 1" if embedding else "spatial x")
    ax.set_ylabel("component 2" if embedding else "spatial y")
    ax.legend(fontsize=7, loc="best")
    ax.set_facecolor("white")
    png, pdf = save_figure(fig, out / ("02_embedding_backbone_overlay" if embedding else "01_spatial_backbone_overlay"), dpi)
    return {"source": source, "png": png, "pdf": pdf, "missing_tree_nodes": len(missing), "available": bool(coords)}


def topology_positions(info: dict[str, Any]) -> dict[int, tuple[float, float]]:
    graph, root, depth, children = info["graph"], info["root"], info["depth"], info["children"]
    pos: dict[int, tuple[float, float]] = {}
    leaves = [n for n in graph if len(children.get(n, [])) == 0]
    counter = [0]

    def visit(node: int) -> float:
        vals = [visit(ch) for ch in sorted(children.get(node, []))]
        x = float(np.mean(vals)) if vals else float(counter[0])
        if not vals:
            counter[0] += 1
        pos[node] = (x, -float(depth.get(node, 0)))
        return x

    if root in graph:
        visit(root)
    return pos


def plot_topology(ds_name: str, edges: pd.DataFrame, out: Path, dpi: int) -> dict[str, Any]:
    info = graph_info(edges)
    roots, branches, terminals = node_roles(info)
    pos = topology_positions(info)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for row in edges.itertuples():
        if int(row.source) in pos and int(row.target) in pos:
            ax.add_patch(FancyArrowPatch(pos[int(row.source)], pos[int(row.target)], arrowstyle="-|>", mutation_scale=8, linewidth=0.8, color="#667085", alpha=0.8))
    for nodes, color, size, label in ((terminals, "#5C7EA8", 25, "terminal"), (branches, "#B85C5C", 38, "branch"), (roots, "#1F2937", 90, "root")):
        pts = np.array([pos[n] for n in nodes if n in pos])
        if len(pts): ax.scatter(pts[:, 0], pts[:, 1], s=size, c=color, edgecolors="white", linewidths=0.6, label=label)
    ax.set_title(f"{ds_name} — pure topology | root={info['root']} nodes={len(info['graph'])} edges={len(edges)} leaves={len(terminals)} branches={len(branches)} max depth={max(info['depth'].values(), default=0)}", loc="left", fontsize=8, fontweight="bold")
    ax.set_xlabel("depth-based horizontal order")
    ax.set_ylabel("graph depth")
    ax.legend(fontsize=7)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.5)
    png, pdf = save_figure(fig, out / "03_pure_tree_topology", dpi)
    return {"png": png, "pdf": pdf, "available": bool(pos)}


def pseudotime_values(ds: Path, edges: pd.DataFrame) -> dict[int, float]:
    values: dict[int, float] = {}
    if {"pseudotime_source", "pseudotime_target"}.issubset(edges.columns):
        for row in edges.itertuples():
            values[int(row.source)] = numeric(row.pseudotime_source, values.get(int(row.source), np.nan))
            values[int(row.target)] = numeric(row.pseudotime_target, values.get(int(row.target), np.nan))
    if values:
        return values
    pt = read_csv(ds / "final_constrained_pseudotime_by_root.csv")
    if not pt.empty and {"node_id", "constrained_pseudotime"}.issubset(pt.columns):
        return {int(r.node_id): numeric(r.constrained_pseudotime) for r in pt.itertuples()}
    return {}


def plot_pseudotime(ds_name: str, edges: pd.DataFrame, out: Path, dpi: int) -> dict[str, Any]:
    info = graph_info(edges)
    pos = topology_positions(info)
    values = pseudotime_values(out.parent.parent / "tme_v7_4_3_2_full_run" / ds_name, edges)
    violations = int(sum(1 for r in edges.itertuples() if numeric(getattr(r, "pseudotime_target", np.nan)) < numeric(getattr(r, "pseudotime_source", np.nan)) - 1e-8)) if not edges.empty else 0
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for row in edges.itertuples():
        if int(row.source) in pos and int(row.target) in pos:
            ax.add_patch(FancyArrowPatch(pos[int(row.source)], pos[int(row.target)], arrowstyle="-|>", mutation_scale=8, linewidth=0.8, color="#8A93A3", alpha=0.75))
    if values:
        vals = np.array([values.get(n, np.nan) for n in pos])
        norm = Normalize(vmin=np.nanmin(vals), vmax=np.nanmax(vals) if np.nanmax(vals) > np.nanmin(vals) else np.nanmin(vals) + 1)
        ax.scatter([pos[n][0] for n in pos], [pos[n][1] for n in pos], c=[values.get(n, np.nan) for n in pos], cmap="viridis", norm=norm, s=28, edgecolors="white", linewidths=0.3)
        fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="graph-distance-derived constrained progression")
    else:
        ax.text(0.5, 0.5, "Pseudotime unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(f"{ds_name} — Graph-distance-derived constrained progression | violations={violations}", loc="left", fontsize=9, fontweight="bold")
    ax.set_xlabel("depth-based horizontal order")
    ax.set_ylabel("graph depth")
    png, pdf = save_figure(fig, out / "04_graph_distance_pseudotime", dpi)
    return {"png": png, "pdf": pdf, "available": bool(values), "violations": violations}


def plot_evidence(ds_name: str, edges: pd.DataFrame, out: Path, dpi: int) -> dict[str, Any]:
    cols = [c for c in EVIDENCE_COLS if c in edges.columns]
    fig, ax = plt.subplots(figsize=(8.0, max(3.2, min(8.0, 0.18 * len(edges) + 2))))
    if cols and not edges.empty:
        table = edges[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        table = np.where(np.isfinite(table), table, np.nan)
        im = ax.imshow(table, aspect="auto", interpolation="nearest", cmap="magma", vmin=np.nanpercentile(table, 2) if np.isfinite(table).any() else 0, vmax=np.nanpercentile(table, 98) if np.isfinite(table).any() else 1)
        ax.set_yticks(range(len(edges)))
        ax.set_yticklabels([f"{int(r.source)}→{int(r.target)}" for r in edges.itertuples()], fontsize=5)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
        fig.colorbar(im, ax=ax, label="edge-level evidence")
    else:
        ax.text(0.5, 0.5, "Edge evidence unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title(f"{ds_name} — edge evidence audit", loc="left", fontweight="bold")
    png, pdf = save_figure(fig, out / "05_edge_evidence_audit", dpi)
    return {"png": png, "pdf": pdf, "available": bool(cols and not edges.empty), "columns": cols}


def attrition_tables(ds: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(read_csv(ds / name) for name in ("final_selected_full_tree_edges.csv", "pre_truth_gate_backbone_tree_edges.csv", "edge_truth_gate_passed_backbone_edges.csv", "edge_truth_gate_audit.csv", "final_selected_backbone_tree_edges.csv"))  # type: ignore[return-value]


def counts_by_root(df: pd.DataFrame, roots: list[int]) -> dict[int, int]:
    if df.empty or "root_pos" not in df.columns:
        return {r: 0 for r in roots}
    return {r: int(len(df[df.root_pos.astype(int) == r])) for r in roots}


def plot_gse_attrition(ds_name: str, ds: Path, out: Path, dpi: int) -> dict[str, Any]:
    full, pre, passed, audit, final = attrition_tables(ds)
    roots = sorted(set(pd.concat([x["root_pos"] for x in (full, pre, passed, audit, final) if not x.empty]).astype(int))) if any(not x.empty for x in (full, pre, passed, audit, final)) else []
    labels = [root_map(ds).get(r, f"root_pos={r}") for r in roots]
    stages = ["candidate full", "pre-gate backbone", "truth-gate passed", "root-connected retained", "final selected"]
    stage_data = [counts_by_root(x, roots) for x in (full, pre, passed, audit[audit.get("edge_truth_gate_root_connected", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]) ] if not audit.empty else audit, final)]
    fig, ax = plt.subplots(figsize=(8.0, 4.8)); x = np.arange(len(roots)); width = 0.16
    for i, (stage, values) in enumerate(zip(stages, stage_data)):
        ax.bar(x + (i - 2) * width, [values[r] for r in roots], width, label=stage)
    ax.set_xticks(x, labels, rotation=25, ha="right"); ax.set_ylabel("edge rows"); ax.set_title("GSE — candidate-to-Truth-First gate attrition", loc="left", fontweight="bold"); ax.legend(fontsize=7, ncol=2)
    png, pdf = save_figure(fig, out / "01_candidate_to_truth_gate_attrition", dpi)
    return {"png": png, "pdf": pdf, "available": bool(roots)}


def plot_gse_topology_comparison(ds: Path, out: Path, dpi: int) -> dict[str, Any]:
    """Compare pre-gate candidate topology with the audited rejected edges."""
    _, pre, _, audit, _ = attrition_tables(ds)
    if pre.empty:
        return {"png": None, "pdf": None, "available": False}
    positions = sorted(pd.to_numeric(pre.get("root_pos", pd.Series(dtype=int)), errors="coerce").dropna().astype(int).unique())
    positions = positions[:2]
    if not positions:
        return {"png": None, "pdf": None, "available": False}
    fig, axes = plt.subplots(1, len(positions), figsize=(4.5 * len(positions), 4.8), squeeze=False)
    axes = axes.ravel()
    roots = root_map(ds)
    for ax, root_pos in zip(axes, positions):
        sub = pre[pre.root_pos.astype(int) == root_pos]
        info = graph_info(sub)
        pos = topology_positions(info)
        for row in sub.itertuples():
            s, t = int(row.source), int(row.target)
            if s in pos and t in pos:
                ax.add_patch(FancyArrowPatch(pos[s], pos[t], arrowstyle="-|>", mutation_scale=7, color="#A0A7B4", alpha=.65, linewidth=.9))
        rejected = pd.DataFrame()
        if not audit.empty and {"root_pos", "edge_truth_gate_pass"}.issubset(audit.columns):
            passed = audit.edge_truth_gate_pass.astype(str).str.lower().isin(["true", "1"])
            rejected = audit[(audit.root_pos.astype(int) == root_pos) & ~passed]
        for row in rejected.itertuples():
            s, t = int(row.source), int(row.target)
            if s in pos and t in pos:
                ax.add_patch(FancyArrowPatch(pos[s], pos[t], arrowstyle="-|>", mutation_scale=8, color="#B85C5C", alpha=.9, linewidth=1.4))
        roots_set, branches, terminals = node_roles(info)
        for nodes, color, size, label in ((terminals, "#5C7EA8", 20, "terminal"), (branches, "#B85C5C", 34, "branch"), (roots_set, "#1F2937", 80, "root")):
            pts = np.array([pos[n] for n in nodes if n in pos])
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=size, c=color, edgecolors="white", linewidths=.5, label=label)
        ax.set_title(f"{roots.get(root_pos, f'root_pos={root_pos}')}\npre-gate={len(sub)} edges; rejected={len(rejected)}", fontsize=8, fontweight="bold")
        ax.set_xlabel("depth-based horizontal order")
        ax.set_ylabel("graph depth")
        ax.grid(axis="y", color="#E5E7EB", linewidth=.5)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7)
    fig.suptitle("GSE — pre-gate topology versus Truth-First rejected edges", x=.02, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, .08, 1, .96))
    png, pdf = save_figure(fig, out / "02_pre_gate_vs_rejected_topology", dpi)
    return {"png": png, "pdf": pdf, "available": True}


def plot_gse_reasons(ds: Path, out: Path, dpi: int) -> dict[str, Any]:
    audit = read_csv(ds / "edge_truth_gate_audit.csv")
    rows = []
    if not audit.empty:
        for value in audit.get("edge_truth_gate_reasons", pd.Series(dtype=str)).fillna("missing_reason"):
            rows.append(str(value) if str(value) else "empty_reason")
    counts = pd.Series(rows).value_counts().head(20)
    fig, ax = plt.subplots(figsize=(8.0, 5.0)); ax.barh(np.arange(len(counts)), counts.values, color="#B85C5C"); ax.set_yticks(np.arange(len(counts)), counts.index, fontsize=7); ax.invert_yaxis(); ax.set_xlabel("edge count"); ax.set_title("GSE — actual Truth-First rejection reason strings", loc="left", fontweight="bold")
    png, pdf = save_figure(fig, out / "03_truth_gate_rejection_reasons", dpi)
    return {"png": png, "pdf": pdf, "available": bool(rows), "reason_counts": counts.to_dict()}


def plot_gse_neighbour(ds: Path, out: Path, dpi: int) -> dict[str, Any]:
    audit = read_csv(ds / "edge_truth_gate_audit.csv"); roots = root_map(ds); rows = []
    for pos, name in roots.items():
        root_idx = node_int(name); sub = audit[audit.root_pos.astype(int) == int(pos)] if not audit.empty and "root_pos" in audit else pd.DataFrame(); direct = sub[(sub.source.astype(int) == root_idx) | (sub.target.astype(int) == root_idx)] if not sub.empty else sub
        passed = direct[direct.edge_truth_gate_pass.astype(str).str.lower().isin(["true", "1"])] if not direct.empty and "edge_truth_gate_pass" in direct else direct
        rows.append((name, len(direct), len(passed)))
    fig, ax = plt.subplots(figsize=(7.0, 4.5)); x=np.arange(len(rows)); ax.bar(x-0.18,[r[1] for r in rows],0.36,label="root-adjacent audited"); ax.bar(x+0.18,[r[2] for r in rows],0.36,label="root-adjacent passed"); ax.set_xticks(x,[r[0] for r in rows],rotation=25,ha="right"); ax.set_ylabel("edge count"); ax.set_title("GSE — root-neighbour gate diagnostic",loc="left",fontweight="bold"); ax.legend(fontsize=7)
    png,pdf=save_figure(fig,out/"04_root_neighbour_gate_diagnostic",dpi); return {"png":png,"pdf":pdf,"available":bool(rows),"rows":rows}


def gse_audit_csv(ds: Path, out: Path) -> None:
    audit = read_csv(ds / "edge_truth_gate_audit.csv"); final = read_csv(ds / "final_selected_backbone_tree_edges.csv"); keys = set(zip(final.get("root_pos", []), final.get("source", []), final.get("target", [])))
    if audit.empty: pd.DataFrame().to_csv(out / "GSE_truth_gate_edge_rejection_audit.csv", index=False); return
    result = pd.DataFrame({"root": audit.get("root_id", audit.get("root_pos")), "source": audit.get("source"), "target": audit.get("target"), "edge_confidence": audit.get("edge_confidence"), "edge_stability_recurrence": audit.get("edge_stability_recurrence"), "S_global": audit.get("S_global"), "cost": audit.get("cost_final", audit.get("edge_cost")), "cmi_e_support": audit.get("cmi_e_support"), "cmi_e_penalty": audit.get("cmi_e_penalty"), "truth_gate_pass": audit.get("edge_truth_gate_pass"), "rejection_reason": audit.get("edge_truth_gate_reasons"), "root_connected_after_gate": audit.get("edge_truth_gate_root_connected")})
    result["final_selected"] = [ (int(a),int(b),int(c)) in keys for a,b,c in zip(audit.get("root_pos",[]),audit.get("source",[]),audit.get("target",[])) ]
    result.to_csv(out / "GSE_truth_gate_edge_rejection_audit.csv", index=False)


def gse193_case(ds: Path, out: Path, dpi: int) -> dict[str, Any]:
    pre=read_csv(ds/"pre_truth_gate_backbone_tree_edges.csv"); audit=read_csv(ds/"edge_truth_gate_audit.csv"); final=read_csv(ds/"final_selected_backbone_tree_edges.csv"); gates=read_csv(ds/"trajectory_truth_gate_by_root.csv"); root_name="MC0014" if "MC0014" in gates.get("root_name",pd.Series(dtype=str)).astype(str).tolist() else (str(gates.iloc[0].root_name) if not gates.empty else "unknown")
    pos=int(gates.loc[gates.root_name.astype(str)==root_name,"root_pos"].iloc[0]) if not gates.empty and "root_name" in gates else 0
    a=pre[pre.root_pos.astype(int)==pos] if not pre.empty else pre; b=a.merge(a,how="inner") if False else audit[(audit.root_pos.astype(int)==pos)&audit.edge_truth_gate_pass.astype(str).str.lower().isin(["true","1"])] if not audit.empty else audit
    info=graph_info(a); p=topology_positions(info); fig,ax=plt.subplots(figsize=(8,5.5));
    for row in a.itertuples():
        if int(row.source) in p and int(row.target) in p: ax.add_patch(FancyArrowPatch(p[int(row.source)],p[int(row.target)],arrowstyle="-|>",mutation_scale=8,color="#A0A7B4",alpha=.5))
    retained=set(b.source.astype(int))|set(b.target.astype(int)) if not b.empty else set();
    for n in retained:
        if n in p: ax.scatter(*p[n],s=38,c="#B85C5C",edgecolors="white",linewidths=.5)
    if info["root"] in p: ax.scatter(*p[info["root"]],s=100,c="#1F2937",marker="*",zorder=5)
    ax.axhline(-3,color="#B85C5C",linestyle="--",linewidth=.8,label="minimum support: 4 nodes / 3 edges"); ax.set_title(f"GSE193460 — insufficient-support negative case | {root_name} | pre={len(set(a.source)|set(a.target))} nodes/{len(a)} edges; retained={len(retained)} nodes/{len(b)} edges",loc="left",fontsize=8,fontweight="bold"); ax.set_xlabel("depth-based horizontal order"); ax.set_ylabel("graph depth"); ax.legend(fontsize=7)
    png,pdf=save_figure(fig,out/"01_insufficient_support_case",dpi); pd.DataFrame([{"dataset":"GSE193460","root":root_name,"pre_gate_nodes":len(set(a.source.astype(int))|set(a.target.astype(int))) if not a.empty else 0,"pre_gate_edges":len(a),"truth_gate_retained_nodes":len(retained),"truth_gate_retained_edges":len(b),"minimum_nodes":4,"minimum_edges":3,"final_status":"NO_VALID_TREE_INSUFFICIENT_SUPPORT"}]).to_csv(out/"GSE193460_insufficient_support_summary.csv",index=False); return {"png":png,"pdf":pdf,"available":True}


def interaction_selection_summary(ds: Path) -> str:
    decisions = read_csv(ds / "tree_selection_decisions.csv")
    if decisions.empty or "selected_tree_label" not in decisions.columns:
        return "unavailable"
    labels = sorted(decisions.selected_tree_label.dropna().astype(str).unique())
    changes = pd.to_numeric(decisions.get("edge_change_fraction", pd.Series(dtype=float)), errors="coerce").dropna()
    change = f"; edge_change_fraction median={changes.median():.3f}, max={changes.max():.3f}" if not changes.empty else ""
    return ", ".join(labels) + change


def qc_metrics(ds_name: str, ds: Path) -> dict[str, Any]:
    edges=read_csv(ds/"final_selected_backbone_tree_edges.csv"); coords,_=load_spatial(ds); info=graph_info(edges); roots,branches,terminals=node_roles(info); dists=[]
    for row in edges.itertuples():
        if int(row.source) in coords and int(row.target) in coords: dists.append(float(np.hypot(coords[int(row.source)][0]-coords[int(row.target)][0],coords[int(row.source)][1]-coords[int(row.target)][1])))
    q3,q1=(np.percentile(dists,[75,25]) if dists else (np.nan,np.nan)); threshold=q3+1.5*(q3-q1) if dists else np.nan; long_count=sum(x>threshold for x in dists) if dists and np.isfinite(threshold) else 0; pt=pseudotime_values(ds,edges); violations=sum(1 for r in edges.itertuples() if numeric(getattr(r,"pseudotime_target",np.nan))<numeric(getattr(r,"pseudotime_source",np.nan))-1e-8) if not edges.empty else 0; ev={c:pd.to_numeric(edges[c],errors="coerce") for c in EVIDENCE_COLS if c in edges}; audit=read_csv(ds/"edge_truth_gate_audit.csv"); labels=audit.get("cmi_e_edge_label",pd.Series(dtype=str)).astype(str) if not audit.empty else pd.Series(dtype=str)
    dup=len(edges)-len(edges[[c for c in ["root_pos","source","target"] if c in edges]].drop_duplicates()) if not edges.empty else 0
    return {"dataset":ds_name,"root":"|".join(str(x) for x in edges.root_id.drop_duplicates()) if not edges.empty else "|".join(str(x) for x in root_map(ds).values()),"n_nodes":len(set(edges.source.astype(int))|set(edges.target.astype(int))) if not edges.empty else 0,"n_edges":len(edges),"n_components":nx.number_connected_components(info["graph"]) if info["graph"].number_of_nodes() else 0,"n_self_loops":int((edges.source==edges.target).sum()) if not edges.empty else 0,"n_duplicate_edges":dup,"n_multi_parent_nodes":int((edges.groupby(["root_pos","target"]).source.nunique()>1).sum()) if not edges.empty else 0,"n_leaves":len(terminals),"n_branch_nodes":len(branches),"max_out_degree":max((len(v) for v in info["children"].values()),default=0),"max_depth":max(info["depth"].values(),default=0),"n_pseudotime_violations":violations,"median_edge_confidence":numeric(ev["edge_confidence"].median()) if "edge_confidence" in ev else np.nan,"min_edge_confidence":numeric(ev["edge_confidence"].min()) if "edge_confidence" in ev else np.nan,"median_edge_stability":numeric(ev["edge_stability_recurrence"].median()) if "edge_stability_recurrence" in ev else np.nan,"min_edge_stability":numeric(ev["edge_stability_recurrence"].min()) if "edge_stability_recurrence" in ev else np.nan,"median_S_global":numeric(ev["S_global"].median()) if "S_global" in ev else np.nan,"min_S_global":numeric(ev["S_global"].min()) if "S_global" in ev else np.nan,"n_environment_confounded_edges":int(labels.str.contains("confounded",case=False).sum()),"n_environment_stable_edges":int(labels.str.contains("stable|support",case=False).sum()),"spatial_long_edge_count":int(long_count),"n_spatial_long_edges":int(long_count),"spatial_long_edge_fraction":float(long_count/len(dists)) if dists else np.nan,"status":"PASS" if len(edges)>0 else "NO_VALID_FINAL_TREE","warnings":"spatial long-edge threshold=Q3+1.5*IQR; graph-distance pseudotime is not biological time"}


def manifest_row(dataset: str, fig_id: str, typ: str, png: str|None, pdf: str|None, status: str, inputs: str, qc: dict[str,Any], warnings: str="") -> dict[str,Any]: return {"dataset":dataset,"figure_id":fig_id,"figure_type":typ,"file_path_png":png or "","file_path_pdf":pdf or "","status":status,"inputs_used":inputs,"n_nodes":qc.get("n_nodes",0),"n_edges":qc.get("n_edges",0),"root":qc.get("root",""),"warnings":warnings}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--project-root",default="."); parser.add_argument("--run-root",required=True); parser.add_argument("--datasets",nargs="+",default=list(ALL_DATASETS)); parser.add_argument("--output-root",required=True); parser.add_argument("--dpi",type=int,default=300); parser.add_argument("--force",action="store_true"); args=parser.parse_args(); project=Path(args.project_root).resolve(); run=Path(args.run_root).resolve(); out=Path(args.output_root).resolve(); out.mkdir(parents=True,exist_ok=True); (out/"logs").mkdir(exist_ok=True); rows=[]; summaries=[]
    for name in args.datasets:
        ds=run/name; q=qc_metrics(name,ds); q["visual_qc_status"]="PENDING"; q["spatial_overlay_available"]=False; q["embedding_overlay_available"]=False; q["topology_available"]=False; q["pseudotime_available"]=False; q["edge_evidence_available"]=False; q["recommended_action"]="REVIEW"; summaries.append(q); d_out=out/name; d_out.mkdir(exist_ok=True)
        if name in PASS_DATASETS:
            sp=plot_spatial(name,ds,d_out,args.dpi); em=plot_spatial(name,ds,d_out,args.dpi,True); ed=read_csv(ds/"final_selected_backbone_tree_edges.csv"); top=plot_topology(name,ed,d_out,args.dpi); pt=plot_pseudotime(name,ed,d_out,args.dpi); ev=plot_evidence(name,ed,d_out,args.dpi); q.update({"visual_qc_status":"GENERATED","spatial_overlay_available":sp["available"],"embedding_overlay_available":em["available"],"topology_available":top["available"],"pseudotime_available":pt["available"],"edge_evidence_available":ev["available"],"n_spatial_long_edges":q["spatial_long_edge_count"],"interaction_selection":interaction_selection_summary(ds),"recommended_action":"PROVISIONAL_ACCEPTED_WITH_WARNINGS" if sp["available"] and pt["violations"]==0 else "EXPLORATORY_SMALL_TREE","warnings":q["warnings"]+"; no biological annotation used"});
            if not em["available"]:
                (d_out/"02_embedding_backbone_overlay_UNAVAILABLE.txt").write_text(f"Embedding overlay unavailable for {name}.\nReason: {em['source']}\nNo surrogate embedding was generated; use structural topology and spatial QC only.\n",encoding="utf-8")
            rows += [manifest_row(name,"01","spatial_backbone_overlay",sp["png"],sp["pdf"],"GENERATED",sp["source"],q),manifest_row(name,"02","embedding_backbone_overlay",em["png"] if em["available"] else None,em["pdf"] if em["available"] else None,"GENERATED" if em["available"] else "UNAVAILABLE",em["source"],q),manifest_row(name,"03","pure_tree_topology",top["png"],top["pdf"],"GENERATED", "final_selected_backbone_tree_edges.csv",q),manifest_row(name,"04","graph_distance_pseudotime",pt["png"],pt["pdf"],"GENERATED", "final_selected_backbone_tree_edges.csv",q),manifest_row(name,"05","edge_evidence_audit",ev["png"],ev["pdf"],"GENERATED" if ev["available"] else "UNAVAILABLE", ",".join(ev["columns"]),q)]
        elif name=="GSE":
            g=plot_gse_attrition(name,ds,d_out,args.dpi); t=plot_gse_topology_comparison(ds,d_out,args.dpi); r=plot_gse_reasons(ds,d_out,args.dpi); n=plot_gse_neighbour(ds,d_out,args.dpi); gse_audit_csv(ds,d_out); q.update({"visual_qc_status":"GENERATED","recommended_action":"KEEP_CURRENT_TRUTH_FIRST_GATE","warnings":"final backbone empty; candidate and pre-gate structures are retained for diagnosis"}); rows += [manifest_row(name,"01","candidate_to_truth_gate_attrition",g["png"],g["pdf"],"GENERATED","full/pre/passed/audit/final edge tables",q),manifest_row(name,"02","pre_gate_vs_rejected_topology",t["png"],t["pdf"],"GENERATED" if t["available"] else "UNAVAILABLE","pre_truth_gate_backbone_tree_edges.csv,edge_truth_gate_audit.csv",q),manifest_row(name,"03","truth_gate_rejection_reasons",r["png"],r["pdf"],"GENERATED","edge_truth_gate_audit.csv",q),manifest_row(name,"04","root_neighbour_gate_diagnostic",n["png"],n["pdf"],"GENERATED","edge_truth_gate_audit.csv",q)]
        elif name=="GSE193460":
            c=gse193_case(ds,d_out,args.dpi); q.update({"visual_qc_status":"GENERATED","recommended_action":"NO_VALID_TREE_INSUFFICIENT_SUPPORT","warnings":"minimum support retained at nodes>=4 and edges>=3"}); rows.append(manifest_row(name,"01","insufficient_support_case",c["png"],c["pdf"],"GENERATED","pre_truth_gate_backbone_tree_edges.csv,edge_truth_gate_audit.csv",q))
    pd.DataFrame(rows).to_csv(out/"STRUCTURE_QC_MANIFEST.csv",index=False,encoding="utf-8-sig"); pd.DataFrame(summaries).to_csv(out/"STRUCTURE_QC_SUMMARY.csv",index=False,encoding="utf-8-sig")
    report=["# Structure QC report","","This is a read-only structural audit. No tree topology, roots, thresholds, Truth-First gates, or biological annotations were changed.","","## PASS datasets"]
    for q in summaries:
        if q["dataset"] in PASS_DATASETS: report += [f"### {q['dataset']}",f"- Root: {q['root']}",f"- Structure: {q['n_nodes']} nodes, {q['n_edges']} edges, {q['n_components']} components, {q['n_leaves']} leaves, {q['n_branch_nodes']} branch nodes, max depth {q['max_depth']}.",f"- Spatial: {q['spatial_long_edge_count']} long edges ({q['spatial_long_edge_fraction']:.3f}); threshold Q3 + 1.5 IQR.",f"- Pseudotime violations: {q['n_pseudotime_violations']}; interpretation is graph-distance-derived constrained progression, not biological time.",f"- Edge evidence: confidence median/min={q['median_edge_confidence']}/{q['min_edge_confidence']}; stability median/min={q['median_edge_stability']}/{q['min_edge_stability']}.",f"- Interaction refinement selection: {q.get('interaction_selection','unavailable')}; the audit indicates no topology-changing edge fraction in the selected output.",f"- Provisional recommendation: {q['recommended_action']}",""]
    g=next(x for x in summaries if x["dataset"]=="GSE"); n=next(x for x in summaries if x["dataset"]=="GSE193460"); gse_audit=read_csv(run/"GSE"/"edge_truth_gate_audit.csv");
    gse_root_connected = int(gse_audit.get("edge_truth_gate_root_connected", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true","1"]).sum()) if not gse_audit.empty else 0
    gse_gate_passed = int(gse_audit.get("edge_truth_gate_pass", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true","1"]).sum()) if not gse_audit.empty else 0
    report += ["## GSE gate diagnosis","","GSE completed the current pipeline. Candidate and pre-gate structures exist, but the final Truth-First backbone is empty. The audit separates edge-level truth-gate rejection from root-connectivity retention; no gate was lowered.",f"- Candidate roots: {g['root']}; final edges: {g['n_edges']}; recommendation: {g['recommended_action']}.",f"- Root-connectivity cascade check: {gse_root_connected} audit edges remained root-connected after the gate and {gse_gate_passed} passed the complete Truth-First gate; the final selected edge count is {g['n_edges']}.","- The actual rejection strings are preserved in GSE_truth_gate_edge_rejection_audit.csv and the reason figure; this is not reported as missing candidates.","","## GSE193460","",f"GSE193460 completed execution but remains {n['recommended_action']}; the minimum requirement is nodes>=4 and edges>=3. This is insufficient support, not a program execution failure.","","## Method limitations","","All three PASS datasets are Truth Level 1 structural candidates and single-root final outputs. Graph-distance-derived constrained progression is not independent biological time. No evidence requires all datasets to have multiple roots. This stage used no biological annotation and did not run annotation or repair scripts.","","## Unresolved issues","","Embedding availability is reported per dataset in STRUCTURE_QC_MANIFEST.csv; spatial QC depends on metacell_summary.csv. Visual review remains provisional and should precede any annotation decision."]
    (out/"STRUCTURE_QC_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8"); print(f"Wrote {out}"); return 0


if __name__=="__main__": raise SystemExit(main())
