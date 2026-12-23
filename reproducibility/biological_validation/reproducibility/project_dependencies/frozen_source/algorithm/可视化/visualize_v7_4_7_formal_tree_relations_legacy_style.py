#!/usr/bin/env python
"""Visualize formal v7.4.7 tree-tree relations with the legacy CB visual grammar.

The script recomputes the documented legacy collision/promotion/inhibition
scores on the formal exact-root membership and candidate-graph depth, then
links every root pair to the formal relation-aware MST forest.  It never changes
roots, membership, components, tree edges, direction, or pseudotime.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

DISPLAY_NAMES = {
    "GSE": "GSE",
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium Breast",
    "xenium_lung": "Xenium Lung",
    "xenium_melanoma": "Xenium Melanoma",
    "xenium_pancreatic": "Xenium Pancreatic",
}

# Fourth root remains yellow, matching the approved legacy-style revision.
ROOT_COLORS = [
    "#C62828",
    "#1E5BD7",
    "#15803D",
    "#D5A000",
    "#7C3AED",
    "#0891B2",
    "#EA580C",
    "#DB2777",
]
RELATION_COLORS = {
    "collision": "#C4543C",
    "promotion": "#2F7F5F",
    "inhibition": "#7E57A2",
}
INK = "#202124"
MUTED = "#687078"
LIGHT = "#E5E7EB"
EVENT_THRESHOLD = 0.15
EPS = np.finfo(float).eps


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edge_set(frame: pd.DataFrame) -> set[tuple[int, int]]:
    if frame.empty:
        return set()
    return {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in frame[["source", "target"]].itertuples(index=False, name=None)
    }


def jaccard(left: set, right: set) -> float:
    union = left | right
    return float(len(left & right) / len(union)) if union else 1.0


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / max(denom, EPS))


def robust(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": np.nan, "p95": np.nan, "max": np.nan, "top10_mean": np.nan}
    q90 = float(np.quantile(values, 0.90))
    return {
        "mean": float(np.mean(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "top10_mean": float(np.mean(values[values >= q90])),
    }


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
        }
    )


def pairwise_relations(
    dataset: str,
    data,
    candidate_edges: pd.DataFrame,
    graph_distances: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    roots = data.roots
    mst_by_root = {
        root: edge_set(data.mst[data.mst["root_cluster"].astype(str) == root])
        for root in roots
    }
    pair_rows: list[dict[str, object]] = []
    hotspot_rows: list[dict[str, object]] = []
    for root_a, root_b in combinations(roots, 2):
        a = pd.to_numeric(data.u[f"U_{root_a}"], errors="coerce").fillna(0).to_numpy(float)
        b = pd.to_numeric(data.u[f"U_{root_b}"], errors="coerce").fillna(0).to_numpy(float)
        aa = pd.to_numeric(data.a_raw[f"A_raw_{root_a}"], errors="coerce").fillna(0).to_numpy(float)
        ab = pd.to_numeric(data.a_raw[f"A_raw_{root_b}"], errors="coerce").fillna(0).to_numpy(float)
        ga, gb = graph_distances[root_a], graph_distances[root_b]
        difference = np.abs(aa - ab)
        progression_consistency = np.clip(1.0 - np.abs(ga - gb), 0.0, 1.0)
        state_compatibility = 1.0 - difference
        collision = np.minimum(aa, ab) * (1.0 - difference)
        promotion = aa * ab * state_compatibility * progression_consistency * 0.85
        inhibition = (
            np.maximum(ab * (1.0 - aa), aa * (1.0 - ab))
            * difference
            * (1.0 - progression_consistency)
            * 0.40
        )
        values = {
            "collision": collision,
            "promotion": promotion,
            "inhibition": inhibition,
        }
        support_a = set(np.flatnonzero(a > 1e-12).astype(int))
        support_b = set(np.flatnonzero(b > 1e-12).astype(int))
        row: dict[str, object] = {
            "dataset": dataset,
            "root_a": root_a,
            "root_b": root_b,
            "n_nodes": len(a),
            "support_node_jaccard": jaccard(support_a, support_b),
            "formal_mst_edge_jaccard": jaccard(mst_by_root[root_a], mst_by_root[root_b]),
            "U_cosine": cosine(a, b),
            "A_raw_cosine": cosine(aa, ab),
            "shared_U_mass": float(np.minimum(a, b).sum()),
            "mean_membership_abs_difference": float(np.mean(difference)),
            "mean_progression_consistency": float(np.mean(progression_consistency)),
        }
        for relation, score in values.items():
            summary = robust(score)
            for key, value in summary.items():
                row[f"{relation}_{key}"] = value
            row[f"{relation}_event_present"] = bool(summary["max"] >= EVENT_THRESHOLD)
            order = np.argsort(-score, kind="stable")[:30]
            for rank, node_id in enumerate(order, 1):
                hotspot_rows.append(
                    {
                        "dataset": dataset,
                        "root_a": root_a,
                        "root_b": root_b,
                        "relation": relation,
                        "rank": rank,
                        "node_id": int(node_id),
                        "node_name": str(data.nodes.iloc[node_id]["node_name"]),
                        "score": float(score[node_id]),
                        f"A_raw_{root_a}": float(aa[node_id]),
                        f"A_raw_{root_b}": float(ab[node_id]),
                        f"graph_distance_{root_a}": float(ga[node_id]),
                        f"graph_distance_{root_b}": float(gb[node_id]),
                    }
                )
        row["primary_structural_relation"] = (
            "collision_shared"
            if float(row["collision_top10_mean"]) >= float(row["inhibition_top10_mean"])
            else "inhibition_competitive"
        )
        row["promotion_overlay"] = (
            "high" if float(row["promotion_top10_mean"]) >= EVENT_THRESHOLD else "secondary"
        )
        row["all_relations_present"] = ";".join(
            relation
            for relation in ["collision", "promotion", "inhibition"]
            if bool(row[f"{relation}_event_present"])
        ) or "none"
        pair_rows.append(row)
    return pd.DataFrame(pair_rows), pd.DataFrame(hotspot_rows)


def segments(data, edges: pd.DataFrame) -> np.ndarray:
    if edges.empty:
        return np.empty((0, 2, 2), float)
    xy = data.nodes[["x", "y"]].to_numpy(float)
    source = edges["source"].to_numpy(int)
    target = edges["target"].to_numpy(int)
    return np.stack([xy[source], xy[target]], axis=1)


def draw_edges(ax, data, edges: pd.DataFrame, color: str, width: float, alpha: float, zorder: int):
    seg = segments(data, edges)
    if len(seg):
        ax.add_collection(
            LineCollection(
                seg,
                colors=color,
                linewidths=width,
                alpha=alpha,
                zorder=zorder,
                rasterized=len(seg) > 15000,
            )
        )


def prepare_axis(ax, data, title: str) -> None:
    ax.set_xlim(*data.xlim)
    ax.set_ylim(*data.ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", pad=5)


def draw_background(ax, data, alpha: float = 0.40) -> None:
    cells = data.sampled_cells
    ax.scatter(
        cells["x"],
        cells["y"],
        s=0.8,
        c=LIGHT,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=0,
    )


def draw_anchors(ax, data, roots: Iterable[str]) -> None:
    for root in roots:
        root_index = data.roots.index(root)
        group = data.anchors[data.anchors["root_cluster"].astype(str) == root]
        if group.empty:
            continue
        representative = group.sort_values(
            ["cluster_mass_weight", "anchor_metacell"], ascending=[False, True]
        ).iloc[0]
        ax.scatter(
            representative["x"],
            representative["y"],
            s=150,
            marker="*",
            c=ROOT_COLORS[root_index % len(ROOT_COLORS)],
            edgecolors=INK,
            linewidths=0.8,
            zorder=10,
        )


def draw_root_forest(ax, data, roots: Iterable[str], width: float = 0.75) -> None:
    """Draw shared root edges once in grey to prevent false purple blending."""
    selected = list(roots)
    by_root: dict[str, pd.DataFrame] = {
        root: data.mst[data.mst["root_cluster"].astype(str) == root].copy()
        for root in selected
    }
    counts: dict[tuple[int, int], int] = {}
    for frame in by_root.values():
        for key in edge_set(frame):
            counts[key] = counts.get(key, 0) + 1
    shared_keys = {key for key, count in counts.items() if count > 1}
    if shared_keys:
        shared = pd.DataFrame(
            [{"source": source, "target": target} for source, target in sorted(shared_keys)]
        )
        draw_edges(ax, data, shared, "#7A8188", width + 0.25, 0.72, 3)
    for root, frame in by_root.items():
        if shared_keys:
            keys = [
                (min(int(source), int(target)), max(int(source), int(target)))
                for source, target in frame[["source", "target"]].itertuples(index=False, name=None)
            ]
            frame = frame.loc[[key not in shared_keys for key in keys]]
        index = data.roots.index(root)
        draw_edges(
            ax,
            data,
            frame,
            ROOT_COLORS[index % len(ROOT_COLORS)],
            width,
            0.62,
            4,
        )


def draw_global(ax, data) -> None:
    prepare_axis(ax, data, "A  Formal relation-aware forest")
    draw_background(ax, data, 0.46)
    draw_root_forest(ax, data, data.roots, 0.65)
    draw_anchors(ax, data, data.roots)
    handles = [
        Line2D(
            [0],
            [0],
            color=ROOT_COLORS[i % len(ROOT_COLORS)],
            marker="*",
            markeredgecolor=INK,
            linewidth=1.5,
            label=root,
        )
        for i, root in enumerate(data.roots)
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7, ncol=min(4, len(handles)))


def draw_relation_panel(
    ax,
    data,
    pair: pd.Series,
    hotspots: pd.DataFrame,
    relation: str,
) -> None:
    root_a, root_b = str(pair["root_a"]), str(pair["root_b"])
    prepare_axis(
        ax,
        data,
        f"{relation.capitalize()}  {root_a}–{root_b} | top-decile={pair[f'{relation}_top10_mean']:.3f}",
    )
    draw_background(ax, data, 0.34)
    draw_root_forest(ax, data, [root_a, root_b], 0.85)
    subset = hotspots[
        (hotspots["root_a"].astype(str) == root_a)
        & (hotspots["root_b"].astype(str) == root_b)
        & (hotspots["relation"] == relation)
    ].sort_values("rank").head(20)
    if not subset.empty:
        nodes = data.nodes.iloc[subset["node_id"].to_numpy(int)]
        score = subset["score"].to_numpy(float)
        sizes = 20 + 170 * score / max(float(np.nanmax(score)), EPS)
        ax.scatter(
            nodes["x"],
            nodes["y"],
            s=sizes,
            c=RELATION_COLORS[relation],
            alpha=0.72,
            edgecolors="white",
            linewidths=0.55,
            zorder=7,
        )
    draw_anchors(ax, data, [root_a, root_b])
    ax.text(
        0.02,
        0.02,
        {
            "collision": "shared membership / overlap",
            "promotion": "shared membership + aligned depth",
            "inhibition": "exclusive membership + divergent depth",
        }[relation],
        transform=ax.transAxes,
        color=RELATION_COLORS[relation],
        fontsize=7,
        weight="bold",
    )


def draw_grammar(fig) -> None:
    ax = fig.add_axes([0.055, 0.885, 0.89, 0.075])
    ax.axis("off")
    labels = [
        ("Collision", "shared/overlapping candidate space", "collision"),
        ("Promotion", "aligned progression within shared space", "promotion"),
        ("Inhibition", "competitive/exclusive divergent space", "inhibition"),
    ]
    for index, (title, subtitle, relation) in enumerate(labels):
        x = index / 3 + 0.01
        width = 0.30
        patch = FancyBboxPatch(
            (x, 0.08),
            width,
            0.82,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor="#FAFAF8",
            edgecolor=RELATION_COLORS[relation],
            linewidth=1.1,
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(x + 0.02, 0.61, title, color=RELATION_COLORS[relation], weight="bold", transform=ax.transAxes)
        ax.text(x + 0.02, 0.29, subtitle, color=MUTED, fontsize=7, transform=ax.transAxes)


def make_dataset_figure(
    dataset: str,
    data,
    pairs: pd.DataFrame,
    hotspots: pd.DataFrame,
    output: Path,
    dpi: int,
) -> list[Path]:
    representatives = {
        relation: pairs.sort_values(f"{relation}_top10_mean", ascending=False).iloc[0]
        for relation in ["collision", "promotion", "inhibition"]
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    draw_global(axes[0, 0], data)
    draw_relation_panel(axes[0, 1], data, representatives["collision"], hotspots, "collision")
    draw_relation_panel(axes[1, 0], data, representatives["promotion"], hotspots, "promotion")
    draw_relation_panel(axes[1, 1], data, representatives["inhibition"], hotspots, "inhibition")
    draw_grammar(fig)
    fig.suptitle(
        f"{DISPLAY_NAMES.get(dataset, dataset)} | Formal tree–tree relationships",
        x=0.055,
        y=0.995,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.035, top=0.86, wspace=0.06, hspace=0.12)
    base = output / f"{dataset}_formal_tree_tree_relations_legacy_style"
    paths = [base.with_suffix(ext) for ext in [".png", ".pdf", ".svg"]]
    fig.savefig(paths[0], dpi=dpi, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    return paths


def make_matrix_figure(frame: pd.DataFrame, output: Path, dpi: int) -> list[Path]:
    ordered = frame.copy()
    ordered["pair"] = (
        ordered["dataset"].astype(str)
        + " | "
        + ordered["root_a"].astype(str)
        + "–"
        + ordered["root_b"].astype(str)
    )
    matrix = ordered[
        ["collision_top10_mean", "promotion_top10_mean", "inhibition_top10_mean"]
    ].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.4, max(4.6, 0.28 * len(ordered) + 1.6)))
    image = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0)
    ax.set_xticks(range(3), ["Collision", "Promotion", "Inhibition"])
    ax.set_yticks(range(len(ordered)), ordered["pair"], fontsize=6.5)
    ax.set_title("All formal root pairs | complete relation matrix", loc="left", fontsize=11)
    for i in range(len(ordered)):
        for j in range(3):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if value > max(float(np.nanmax(matrix)) * 0.52, 0.25) else INK,
            )
    fig.colorbar(image, ax=ax, fraction=0.026, pad=0.02, label="Top-decile node score")
    fig.tight_layout()
    base = output / "ALL7_COMPLETE_TREE_TREE_RELATION_MATRIX"
    paths = [base.with_suffix(ext) for ext in [".png", ".pdf", ".svg"]]
    fig.savefig(paths[0], dpi=dpi, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("NicheForest_v7_4_6_all7_reproduction_bundle"),
    )
    parser.add_argument(
        "--formal-root",
        type=Path,
        default=Path("outputs/v7_4_7_0_all7_relation_aware_FINAL"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/CB_figure_v7_4_7_relation_aware_FINAL/05_tree_tree_relations"),
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--max-background-cells", type=int, default=35000)
    parser.add_argument("--dpi", type=int, default=260)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project = args.project_root.resolve()
    bundle = (project / args.bundle).resolve() if not args.bundle.is_absolute() else args.bundle
    formal = (project / args.formal_root).resolve() if not args.formal_root.is_absolute() else args.formal_root
    output = (project / args.output).resolve() if not args.output.is_absolute() else args.output
    output.mkdir(parents=True, exist_ok=True)
    configure_style()

    construction = import_module(
        project / "algorithm" / "可视化" / "make_v7_4_6_frozen_construction_process.py",
        "formal_construction_visualizer",
    )
    relation_audit = import_module(
        project / "algorithm" / "analysis" / "audit_legacy_interactions_on_frozen_v746.py",
        "formal_relation_equations",
    )

    pair_frames, hotspot_frames, figure_paths = [], [], []
    status_rows = []
    for dataset in args.datasets:
        data = construction.load_dataset(
            bundle,
            dataset,
            args.max_background_cells,
            formal / "trees",
        )
        # Expose A_raw to the plotting data object without changing the source dataclass.
        data.a_raw = pd.read_csv(formal / "trees" / dataset / "A_RAW_BY_NODE.csv")
        candidate_edges = pd.read_csv(bundle / "data" / dataset / "candidate_graph_edges.csv")
        distances = relation_audit.graph_distances(
            candidate_edges,
            data.anchors[["root_cluster", "anchor_metacell"]],
            data.nodes["node_name"],
            data.roots,
        )
        pairs, hotspots = pairwise_relations(dataset, data, candidate_edges, distances)
        pair_frames.append(pairs)
        hotspot_frames.append(hotspots)
        dataset_dir = output / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(dataset_dir / "COMPLETE_ROOT_PAIR_RELATIONS.csv", index=False, encoding="utf-8-sig")
        hotspots.to_csv(dataset_dir / "NODE_RELATION_HOTSPOTS.csv", index=False, encoding="utf-8-sig")
        created = make_dataset_figure(dataset, data, pairs, hotspots, dataset_dir, args.dpi)
        figure_paths.extend(created)
        status_rows.append(
            {
                "dataset": dataset,
                "status": "complete",
                "n_roots": len(data.roots),
                "n_root_pairs": len(pairs),
                "n_figures": len(created),
            }
        )
        print(f"[COMPLETE] {dataset}: {len(pairs)} root pairs", flush=True)

    all_pairs = pd.concat(pair_frames, ignore_index=True)
    all_hotspots = pd.concat(hotspot_frames, ignore_index=True, sort=False)
    all_pairs.to_csv(output / "PAIRWISE_TREE_RELATIONS_ALL7.csv", index=False, encoding="utf-8-sig")
    all_hotspots.to_csv(output / "NODE_RELATION_HOTSPOTS_ALL7.csv", index=False, encoding="utf-8-sig")
    figure_paths.extend(make_matrix_figure(all_pairs, output, args.dpi))
    pd.DataFrame(status_rows).to_csv(output / "RUN_MANIFEST.csv", index=False, encoding="utf-8-sig")

    readme = """# Formal v7.4.7 tree-tree relationships

This folder reproduces the old collision / promotion / inhibition visual grammar
on the formally adopted relation-aware forest.

- Collision: shared membership and overlapping candidate space.
- Promotion: an aligned-progression overlay inside shared candidate space.
- Inhibition: membership exclusivity combined with divergent root-relative depth.

The three scores are not mutually exclusive. Every current root pair is included
in `PAIRWISE_TREE_RELATIONS_ALL7.csv`; no pair is selected or removed according
to visual appearance. Stars are highest-mass members of the exact formal anchor
sets. Tree edges are the formal v7.4.7 relation-aware MST edges.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    manifest_rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "OUTPUT_MANIFEST.csv":
            manifest_rows.append(
                {
                    "path": str(path.relative_to(output)),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(
        output / "OUTPUT_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )
    all7_complete = set(args.datasets) == set(DATASETS)
    status = {
        "status": "PASS_ALL7_COMPLETE" if all7_complete else "PASS_REQUESTED_DATASETS_COMPLETE",
        "formal_method_id": "v7.4.7.0_all7_collision_promotion_inhibition_FINAL",
        "datasets_complete": list(args.datasets),
        "n_root_pairs": int(len(all_pairs)),
        "event_threshold": EVENT_THRESHOLD,
        "tree_or_membership_modified_by_visualization": False,
    }
    (output / "STATUS.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
