"""Compatibility re-export of the exact CB v6.1 refinement implementation."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

_path = Path(r"D:\桌面\BASE_CASCAT\algorithms\tree_refinement_before_after_v6_1.py")
if str(_path.parent) not in sys.path:
    sys.path.insert(0, str(_path.parent))
_spec = importlib.util.spec_from_file_location("_cb_tree_refinement_v6_1", _path)
if _spec is None or _spec.loader is None:
    raise ImportError(_path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
for _name, _value in vars(_module).items():
    if not _name.startswith("__"):
        globals()[_name] = _value

_DISPLAY_K = {
    "GSE": 14,
    "GSE193460": 21,
    "GSE245582": 35,
    "xenium_breast": 35,
    "xenium_lung": 34,
    "xenium_melanoma": 32,
    "xenium_pancreatic": 35,
}


def load_cluster_data(project_root, final_root, dataset, random_state, min_clusters, max_clusters):
    """Exact CB loader with fixed accepted display k for modern metacell counts."""
    from cb_reference_cluster_cache import install_frozen_cluster_loader, prepare_numba_cache
    prepare_numba_cache(project_root)
    latent_mod, cluster_mod = setup_imports(project_root)
    install_frozen_cluster_loader(cluster_mod, project_root)
    cluster_mod.FINAL_ROOT_OVERRIDE = final_root
    cluster_data = cluster_mod.load_cluster_inputs(
        project_root,
        dataset,
        int(_DISPLAY_K.get(str(dataset), max_clusters)),
        latent_mod,
        int(min_clusters),
        int(max_clusters),
        int(random_state),
    )
    return cluster_mod, cluster_data


_module.load_cluster_data = load_cluster_data
_original_build_one = _module.build_one
_original_draw_edges = _module.draw_edges


def _prune_for_display(edges):
    if edges is None or edges.empty or len(edges) <= 56:
        return edges
    parts = []
    for root_pos, frame in edges.groupby("root_pos", dropna=False):
        limit = 16 if pd.isna(root_pos) or int(root_pos) < 0 else 40
        parts.append(prune_edges_for_display(frame, max_edges=limit, score_quantile=0.42))
    return pd.concat(parts, ignore_index=True) if parts else edges.iloc[0:0].copy()


def draw_edges(ax, edges, node_xy, **kwargs):
    """Visual-only pruning; the full edge tables remain available to the audit."""
    return _original_draw_edges(ax, _prune_for_display(edges), node_xy, **kwargs)


_module.draw_edges = draw_edges


def build_one(project_root, final_root, dataset, args):
    """Keep full audit counts while pruning the modern after-tree for display."""
    figure, audit, context = _original_build_one(project_root, final_root, dataset, args)
    after = context.get("after", pd.DataFrame())
    if after is not None and not after.empty:
        context["after"] = _prune_for_display(after)
        context["changes"] = compute_edge_changes(context["before"], context["after"])
    return figure, audit, context


_module.build_one = build_one
