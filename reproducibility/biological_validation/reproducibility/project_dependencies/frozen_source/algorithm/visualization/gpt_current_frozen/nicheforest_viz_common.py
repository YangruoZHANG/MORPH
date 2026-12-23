#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json
import math
import shutil
import hashlib
from typing import Iterable, Sequence

import h5py
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch
import networkx as nx

# Stable palette inherited from the previous manuscript figures.
RED = "#C84555"
BLUE = "#2F78BD"
GREEN = "#22945F"
ORANGE = "#DE7C20"
TEAL = "#299DA3"
PURPLE = "#7C68A6"
GRAY = "#7F8993"
LIGHT = "#D5DBE1"
INK = "#20252A"
ROOT_COLORS = {"R0": RED, "R1": BLUE, "R2": GREEN, "R3": ORANGE}
ROOT_LABELS = {"R0": "R0: C13", "R1": "R1: C00", "R2": "R2: C21"}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.70,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 5.8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def decode_scalar(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    if isinstance(x, np.generic):
        return x.item()
    return x


def decode_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype.kind in {"S", "O", "U"}:
        return np.asarray([decode_scalar(x) for x in arr], dtype=object)
    return arr


def read_h5_value(obj):
    """Read common AnnData HDF5 encodings without requiring anndata."""
    if isinstance(obj, h5py.Dataset):
        data = obj[()]
        if np.ndim(data) == 0:
            return decode_scalar(data)
        return decode_array(data)
    enc = decode_scalar(obj.attrs.get("encoding-type", ""))
    if enc == "categorical" and {"codes", "categories"}.issubset(obj.keys()):
        codes = np.asarray(obj["codes"][()]).astype(int)
        categories = decode_array(obj["categories"][()])
        vals = np.empty(len(codes), dtype=object)
        vals[:] = None
        ok = codes >= 0
        vals[ok] = categories[codes[ok]]
        return vals
    if enc == "dataframe":
        return read_h5_dataframe_group(obj)
    if enc == "dict":
        return {key: read_h5_value(obj[key]) for key in obj.keys()}
    # Fallback for nested groups.
    return {key: read_h5_value(obj[key]) for key in obj.keys()}


def read_h5_dataframe_group(group: h5py.Group) -> pd.DataFrame:
    order = group.attrs.get("column-order", list(group.keys()))
    order = [decode_scalar(x) for x in order]
    data = {}
    for col in order:
        if col in group:
            value = read_h5_value(group[col])
            if isinstance(value, np.ndarray):
                data[col] = value
    frame = pd.DataFrame(data)
    index_name = decode_scalar(group.attrs.get("_index", ""))
    if index_name and index_name in group:
        idx = read_h5_value(group[index_name])
        if len(idx) == len(frame):
            frame.index = pd.Index(idx.astype(str), name=index_name)
    return frame


def read_h5ad(path: Path, obs_columns: Sequence[str] | None = None, uns_keys: Sequence[str] | None = None) -> dict:
    with h5py.File(path, "r") as f:
        obs_group = f["obs"]
        if obs_columns is None:
            obs_columns = [decode_scalar(x) for x in obs_group.attrs.get("column-order", [])]
        obs_data = {}
        for col in obs_columns:
            if col in obs_group:
                val = read_h5_value(obs_group[col])
                if isinstance(val, np.ndarray):
                    obs_data[col] = val
        # AnnData index may be named in attrs.
        index_name = decode_scalar(obs_group.attrs.get("_index", ""))
        if index_name and index_name in obs_group:
            idx = read_h5_value(obs_group[index_name])
        elif "_index" in obs_group:
            idx = read_h5_value(obs_group["_index"])
        elif "metacell_id" in obs_group:
            idx = read_h5_value(obs_group["metacell_id"])
        else:
            n = len(next(iter(obs_data.values()))) if obs_data else int(f["X"].shape[0])
            idx = np.asarray([str(i) for i in range(n)], dtype=object)
        obs = pd.DataFrame(obs_data, index=pd.Index(decode_array(idx).astype(str), name=index_name or "obs_name"))

        obsm = {}
        if "obsm" in f:
            for key in f["obsm"].keys():
                try:
                    obsm[key] = np.asarray(f["obsm"][key][()])
                except Exception:
                    pass
        uns = {}
        if "uns" in f:
            keys = list(f["uns"].keys()) if uns_keys is None else [k for k in uns_keys if k in f["uns"]]
            for key in keys:
                uns[key] = read_h5_value(f["uns"][key])
    return {"obs": obs, "obsm": obsm, "uns": uns}


def locate_package_root(path: Path | None = None) -> Path:
    if path is not None:
        root = Path(path).expanduser().resolve()
        if (root / "README.md").exists() and (root / "results").exists():
            return root
        raise FileNotFoundError(f"Not a NicheForest frozen package root: {root}")

    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "README.md").exists() and (parent / "results").exists():
            return parent
    windows_default = Path(r"D:\桌面\NicheForest\outputs\NicheForest_current_frozen_complete_package_20260812")
    if windows_default.exists():
        return windows_default
    raise FileNotFoundError("Pass --package-root to the frozen package directory.")


def ensure_output(root: Path, output: Path | None) -> Path:
    out = output or root / "figures/current_frozen_rewrite"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_figure(fig: plt.Figure, stem: Path, dpi: int = 300, tiff: bool = False) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    if tiff:
        fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_axis(ax: plt.Axes, spatial: bool = False, equal: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    if spatial:
        ax.invert_yaxis()
    if equal:
        ax.set_aspect("equal", adjustable="box")


def panel_title(ax: plt.Axes, label: str, title: str, fontsize: float = 8.0) -> None:
    ax.set_title(f"{label}  {title}", loc="left", pad=4, fontsize=fontsize, fontweight="bold")


def section_title(fig: plt.Figure, axes: Iterable[plt.Axes], label: str, title: str, pad: float = 0.014) -> None:
    axes = list(axes)
    y = max(ax.get_position().y1 for ax in axes) + pad
    x = min(ax.get_position().x0 for ax in axes) - 0.008
    fig.text(max(0.012, x), y, f"{label}  {title}", fontsize=10.0, fontweight="bold", va="bottom")


def root_cmap(color: str) -> LinearSegmentedColormap:
    rgb = np.asarray(to_rgb(color))
    dark = np.clip(rgb * 0.55, 0, 1)
    light = 1 - (1 - rgb) * 0.42
    return LinearSegmentedColormap.from_list(f"root_{color}", [dark, rgb, light])


def categorical_colors(values: Sequence, palette_name: str = "tab20") -> tuple[np.ndarray, dict[str, tuple]]:
    series = pd.Series(values).astype(str)
    categories = sorted(series.unique())
    palettes = np.vstack([
        plt.cm.tab20(np.linspace(0, 1, 20)),
        plt.cm.Set3(np.linspace(0, 1, 12)),
        plt.cm.tab20b(np.linspace(0, 1, 20)),
        plt.cm.tab20c(np.linspace(0, 1, 20)),
    ])
    mapping = {cat: tuple(palettes[i % len(palettes)]) for i, cat in enumerate(categories)}
    colors = np.asarray([mapping[v] for v in series])
    return colors, mapping


def coarse_colors(values: Sequence) -> np.ndarray:
    palette = {
        "T_cell": "#4C78A8", "NK_cell": "#7AA6D8", "B_cell": "#2F6B9A",
        "Myeloid": "#E07A5F", "Immune_Other": "#B07AA1", "Neutrophil": "#F2A65A",
        "Eosinophil_Basophil": "#CC79A7", "Epithelial": "#59A14F",
        "Tumor_Epithelial": "#D45087", "Stem_Progenitor": "#AF7AA1",
        "Fibroblast": "#EDC948", "Mesenchymal": "#B6992D", "Pericyte_SMC": "#9C755F",
        "Endothelial": "#76B7B2", "Adipocyte": "#F28E2B", "Other": "#A7ADB4",
        "Tumor / epithelial": "#D45087", "Lymphoid": "#4C78A8", "Myeloid": "#E07A5F",
        "Endothelial / vascular": "#76B7B2", "Stromal / fibroblast": "#EDC948",
        "Perivascular / smooth muscle": "#9C755F", "Unknown": "#A7ADB4",
    }
    return np.asarray([palette.get(str(v), "#B8BDC3") for v in values])


def edge_collection(ax: plt.Axes, coords: np.ndarray, frame: pd.DataFrame, color: str,
                    alpha: float = 0.5, linewidth: float = 0.6, zorder: int = 2,
                    source_col: str = "source", target_col: str = "target") -> None:
    if frame is None or frame.empty:
        return
    pairs = frame[[source_col, target_col]].to_numpy(int)
    valid = (pairs >= 0).all(axis=1) & (pairs[:, 0] < len(coords)) & (pairs[:, 1] < len(coords))
    pairs = pairs[valid]
    if len(pairs) == 0:
        return
    segments = np.stack([coords[pairs[:, 0]], coords[pairs[:, 1]]], axis=1)
    ax.add_collection(LineCollection(segments, colors=color, alpha=alpha, linewidths=linewidth, zorder=zorder))


def load_breast_package(root: Path, candidate_per_root: int = 2200) -> dict:
    r = root / "results/NicheForest_paper_frozen_candidate"
    p6 = r / "P6_frozen_breast"
    phase_a = p6 / "phase_a"
    phase_d = p6 / "phase_d"

    meta = read_h5ad(
        root / "inputs/visualization/metacell_adata.h5ad",
        obs_columns=["source_cluster_id", "major_compartment", "process_scope", "n_cells",
                     "frac_tumor_epithelial", "frac_lymphoid", "frac_myeloid",
                     "frac_endothelial_vascular", "frac_stromal_fibroblast",
                     "frac_perivascular_smooth_muscle"],
    )
    raw = read_h5ad(
        p6 / "relation_input/event/synthetic.h5ad",
        obs_columns=["cell_type_coarse", "cell_type_fine", "spatial_x", "spatial_y"],
    )
    cell_to_metacell = pd.read_csv(
        p6 / "relation_input/formal_metacell/cell_to_metacell_mapping.csv"
    )
    required_mapping_columns = {"cell_name", "metacell_id"}
    if not required_mapping_columns.issubset(cell_to_metacell.columns):
        missing = sorted(required_mapping_columns - set(cell_to_metacell.columns))
        raise ValueError(f"Cell-to-metacell mapping is missing columns: {missing}")
    if cell_to_metacell["cell_name"].duplicated().any():
        raise ValueError("Cell-to-metacell mapping contains duplicate cell_name values")
    cell_to_metacell = cell_to_metacell.set_index("cell_name").reindex(raw["obs"].index)
    if cell_to_metacell["metacell_id"].isna().any():
        raise ValueError("Cell-to-metacell mapping does not cover every raw breast cell")
    metacell_position = pd.Series(
        np.arange(len(meta["obs"]), dtype=int), index=meta["obs"].index.astype(str)
    )
    raw_metacell_index = cell_to_metacell["metacell_id"].astype(str).map(metacell_position)
    if raw_metacell_index.isna().any():
        raise ValueError("Cell-to-metacell mapping contains metacells absent from metacell_adata.h5ad")
    umap = pd.read_csv(root / "inputs/visualization/xenium_breast_metacells_selected_umap.csv")
    if "node_name" not in umap.columns:
        raise ValueError("Frozen UMAP must contain node_name")
    umap = umap.set_index("node_name").reindex(meta["obs"].index)
    if umap[["umap_1", "umap_2"]].isna().any().any():
        raise ValueError("Frozen UMAP does not align with metacell_adata.h5ad")

    nodes = pd.read_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv")
    state_edges = pd.read_csv(phase_a / "T0_STATE_BACKBONE_EDGES.csv")
    t0 = pd.read_csv(phase_a / "T0_FINE_TRAJECTORY_EDGES.csv")
    soft = pd.read_csv(phase_a / "P6_FROZEN_SOFT_MEMBERSHIP.csv").set_index("unit_id")
    soft = soft.reindex(meta["obs"].index).fillna(0.0)
    audit = pd.read_csv(p6 / "P6_RELATION_ABSTENTION_AUDIT.csv")
    final_nodes = pd.read_csv(phase_d / "M6_TFINAL_NODE_ASSIGNMENTS.csv")
    tfinal = pd.read_csv(phase_d / "M6_TFINAL_PRUNED.csv")
    structural = pd.read_csv(phase_d / "PHASE_D_REAL_DATA_STRUCTURAL_AUDIT.csv").iloc[0]

    if int(structural.get("n_relation_calls", 0)) != 0:
        raise ValueError("Frozen breast contract changed: expected zero formal relation calls")
    if int(structural.get("t0_to_t1_added_edges", 0)) != 0 or int(structural.get("t0_to_t1_removed_edges", 0)) != 0:
        raise ValueError("Frozen breast contract changed: expected Tfinal = T0")

    t0_set = {tuple(x) for x in t0[["root_id", "source", "target"]].astype(str).to_numpy()}
    tf_set = {tuple(x) for x in tfinal[["root_id", "source", "target"]].astype(str).to_numpy()}
    if t0_set != tf_set:
        raise ValueError("Tfinal edges differ from T0 in frozen breast package")

    # Candidate subset: deterministic low-cost legal edges inside each T0 root support.
    node_sets = {str(root_id): set(part.node_id.astype(int)) for root_id, part in nodes.groupby("root_id")}
    collected = {root: [] for root in node_sets}
    candidate_path = phase_a / "C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv"
    for chunk in pd.read_csv(candidate_path, chunksize=200000):
        eligible = chunk["trajectory_edge_eligible"].astype(str).str.lower().isin(["true", "1"])
        sub = chunk.loc[eligible, ["source", "target", "D_joint", "edge_graph_role"]]
        for root_id, support in node_sets.items():
            keep = sub.source.astype(int).isin(support) & sub.target.astype(int).isin(support)
            if keep.any():
                collected[root_id].append(sub.loc[keep].copy())
    candidate = {}
    for root_id, parts in collected.items():
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["source", "target", "D_joint", "edge_graph_role"])
        if not frame.empty:
            frame["u"] = np.minimum(frame.source.astype(int), frame.target.astype(int))
            frame["v"] = np.maximum(frame.source.astype(int), frame.target.astype(int))
            frame = frame.sort_values(["D_joint", "u", "v"], kind="mergesort").drop_duplicates(["u", "v"])
            frame = frame.head(candidate_per_root).copy()
        candidate[root_id] = frame

    data = {
        "root": root,
        "results": r,
        "p6": p6,
        "meta_obs": meta["obs"],
        "umap": umap[["umap_1", "umap_2"]].to_numpy(float),
        "spatial": np.asarray(meta["obsm"]["spatial"], dtype=float),
        "raw_obs": raw["obs"],
        "raw_spatial": np.asarray(raw["obsm"]["spatial"], dtype=float),
        "cell_to_metacell": cell_to_metacell.reset_index(),
        "raw_metacell_index": raw_metacell_index.to_numpy(dtype=int),
        "nodes": nodes,
        "state_edges": state_edges,
        "t0": t0,
        "soft": soft,
        "audit": audit,
        "final_nodes": final_nodes,
        "tfinal": tfinal,
        "structural": structural,
        "candidate": candidate,
    }
    # Deterministic colors.
    data["meta_colors"], data["meta_color_map"] = categorical_colors(meta["obs"].get("source_cluster_id", pd.Series(meta["obs"].index, index=meta["obs"].index)))
    raw_coarse = raw["obs"].get("cell_type_coarse", pd.Series(["Other"] * len(raw["obs"]), index=raw["obs"].index))
    data["raw_colors"] = coarse_colors(raw_coarse)
    data["display_tree"], data["display_tree_provenance"] = select_medium_density_tree(tfinal, final_nodes)
    return data


def select_medium_density_tree(edges_all: pd.DataFrame, nodes_all: pd.DataFrame,
                               min_descendant_support: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    display_edges: list[dict] = []
    provenance: list[dict] = []
    for root_id in sorted(nodes_all.root_id.astype(str).unique()):
        edges = edges_all[edges_all.root_id.astype(str).eq(root_id)].copy()
        nodes = nodes_all[nodes_all.root_id.astype(str).eq(root_id)].copy()
        graph = nx.Graph()
        graph.add_edges_from(edges[["source", "target"]].astype(int).itertuples(index=False, name=None))
        roots = nodes[nodes.is_root.astype(bool)].node_id.astype(int).unique().tolist()
        if len(roots) != 1:
            raise ValueError(f"{root_id}: expected one root node, found {roots}")
        base = roots[0]
        parent = {base: None}
        order = [base]
        for source in order:
            for target in sorted(graph.neighbors(source)):
                if target not in parent:
                    parent[target] = source
                    order.append(target)
        subtree = {node: 1 for node in order}
        for node in reversed(order[1:]):
            subtree[parent[node]] += subtree[node]
        reasons: dict[tuple[int, int], set[str]] = {}
        for child in order[1:]:
            if subtree[child] >= min_descendant_support:
                key = tuple(sorted((child, parent[child])))
                reasons.setdefault(key, set()).add(f"descendant_support>={min_descendant_support}")
        for branch, part in nodes.groupby("branch_id", sort=True):
            part = part.sort_values(["pseudotime", "node_id"], kind="mergesort")
            for q in [0.25, 0.50, 0.75, 1.00]:
                target_tau = float(part.pseudotime.quantile(q))
                row = part.assign(delta=(part.pseudotime - target_tau).abs()).sort_values(["delta", "node_id"], kind="mergesort").iloc[0]
                anchor = int(row.node_id)
                path = nx.shortest_path(graph, base, anchor)
                for u, v in zip(path[:-1], path[1:]):
                    reasons.setdefault(tuple(sorted((int(u), int(v)))), set()).add(f"{branch}:tau_q{q:.2f}")
        lookup = {tuple(sorted((int(row.source), int(row.target)))): row for row in edges.itertuples(index=False)}
        for key, why in sorted(reasons.items()):
            row = lookup[key]
            display_edges.append({c: getattr(row, c) for c in edges.columns})
            provenance.append({
                "root_id": root_id,
                "source": key[0], "target": key[1],
                "display_reason": ";".join(sorted(why)),
                "display_edge_is_tfinal_edge": True,
                "min_descendant_support": min_descendant_support,
            })
    return pd.DataFrame(display_edges), pd.DataFrame(provenance)


def draw_breast_background(ax: plt.Axes, data: dict, coords: np.ndarray, spatial: bool = False,
                           alpha: float = 0.16) -> None:
    if spatial:
        ax.scatter(data["raw_spatial"][:, 0], data["raw_spatial"][:, 1], s=0.34,
                   c=data["raw_colors"], alpha=0.28, linewidths=0, rasterized=True, zorder=0)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=3.0, c=data["meta_colors"],
                   alpha=max(alpha, 0.28), linewidths=0, rasterized=True, zorder=0)
    clean_axis(ax, spatial=spatial)


def draw_roots(ax: plt.Axes, data: dict, coords: np.ndarray, nodes: pd.DataFrame | None = None,
               size: float = 64) -> None:
    frame = data["nodes"] if nodes is None else nodes
    roots = frame[frame.is_root.astype(bool)].drop_duplicates(["root_id", "node_id"])
    for root_id, part in roots.groupby("root_id"):
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=size,
                   color=ROOT_COLORS.get(str(root_id), GRAY), edgecolor=INK,
                   linewidth=0.7, zorder=7)


def draw_breast_tree(ax: plt.Axes, data: dict, coords: np.ndarray, edges: pd.DataFrame,
                     nodes: pd.DataFrame, spatial: bool = False, show_nodes: bool = False,
                     alpha: float = 0.68, linewidth: float = 0.55,
                     encode_pseudotime: bool = True) -> None:
    draw_breast_background(ax, data, coords, spatial=spatial, alpha=0.14)
    for root_id in sorted(edges.root_id.astype(str).unique()):
        sube = edges[edges.root_id.astype(str).eq(root_id)]
        if encode_pseudotime:
            subn = nodes[nodes.root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
            tau_by_node = dict(zip(subn.node_id.astype(int), subn.pseudotime.astype(float)))
            pairs = sube[["source", "target"]].to_numpy(int)
            valid = ((pairs[:, 0] >= 0) & (pairs[:, 0] < len(coords)) &
                     (pairs[:, 1] >= 0) & (pairs[:, 1] < len(coords)))
            pairs = pairs[valid]
            if len(pairs):
                segments = np.stack([coords[pairs[:, 0]], coords[pairs[:, 1]]], axis=1)
                edge_tau = np.asarray([
                    0.5 * (tau_by_node.get(int(source), 0.5) +
                           tau_by_node.get(int(target), 0.5))
                    for source, target in pairs
                ])
                colors = root_cmap(ROOT_COLORS.get(root_id, GRAY))(np.clip(edge_tau, 0, 1))
                colors[:, 3] = alpha
                ax.add_collection(LineCollection(
                    segments, colors=colors, linewidths=linewidth, zorder=3
                ))
        else:
            edge_collection(ax, coords, sube, ROOT_COLORS.get(root_id, GRAY), alpha, linewidth, zorder=3)
        if show_nodes:
            subn = nodes[nodes.root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
            idx = subn.node_id.astype(int).to_numpy()
            ax.scatter(coords[idx, 0], coords[idx, 1], s=3.0,
                       c=subn.pseudotime.to_numpy(float),
                       cmap=root_cmap(ROOT_COLORS.get(root_id, GRAY)), vmin=0, vmax=1,
                       alpha=0.36, linewidths=0, rasterized=True, zorder=4)
    draw_roots(ax, data, coords, nodes)


def draw_tau(ax: plt.Axes, data: dict, coords: np.ndarray, nodes: pd.DataFrame | None = None,
             spatial: bool = False) -> None:
    nodes = data["nodes"] if nodes is None else nodes
    draw_breast_background(ax, data, coords, spatial=spatial, alpha=0.10)
    for root_id in sorted(nodes.root_id.astype(str).unique()):
        part = nodes[nodes.root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], s=5.0, c=part.pseudotime.to_numpy(float),
                   cmap=root_cmap(ROOT_COLORS.get(root_id, GRAY)), vmin=0, vmax=1,
                   alpha=0.80, linewidths=0, rasterized=True, zorder=4)
    draw_roots(ax, data, coords, nodes)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def copy_source(path: Path, out: Path, name: str | None = None) -> None:
    shutil.copy2(path, out / (name or path.name))
