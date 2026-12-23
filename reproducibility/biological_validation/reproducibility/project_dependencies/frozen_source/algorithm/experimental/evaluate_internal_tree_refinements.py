from __future__ import annotations

import json
import shutil
from collections import deque
from pathlib import Path


KIT = Path(r"D:\桌面\FYP\BASE_CASCAT\algorithms\unified_eval_kit")
BASE_METHOD = "adaptive_sequential_causal_potential_msf"
BASE_PRED = KIT / "predictions_multiroot_project" / BASE_METHOD
OUT = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
PRED_OUT = OUT / "predictions"


def load_records() -> list[tuple[Path, dict]]:
    records: list[tuple[Path, dict]] = []
    for path in sorted(BASE_PRED.glob("*.json")):
        if path.name == "method_metadata.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if "branch" in record and "tree_edges" in record:
            records.append((path, record))
    return records


def metadata(method: str, note: str) -> dict:
    return {
        "method_name": method,
        "method_version": "internal_tree_refinement_experiment",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": note,
    }


def normalize01(values: list[float]) -> list[float]:
    finite = [float(x) for x in values if x == x and abs(float(x)) != float("inf")]
    if not finite:
        return [0.0 for _ in values]
    lo = min(finite)
    hi = max(finite)
    if hi <= lo:
        return [0.0 for _ in values]
    out = []
    for value in values:
        x = float(value)
        if x != x or abs(x) == float("inf"):
            x = hi
        out.append((x - lo) / (hi - lo))
    return out


class ForestIndex:
    def __init__(self, roots: list[str], edges: list[list[str]]) -> None:
        self.roots = set(roots)
        self.parent: dict[str, str] = {}
        self.children: dict[str, list[str]] = {}
        self.nodes = set(roots)
        for src, dst in edges:
            src = str(src)
            dst = str(dst)
            self.nodes.add(src)
            self.nodes.add(dst)
            self.parent[dst] = src
            self.children.setdefault(src, []).append(dst)
            self.children.setdefault(dst, [])
        for root in roots:
            self.children.setdefault(root, [])

        self.descendant_leaves: dict[str, list[str]] = {}
        for node in self.nodes:
            self.descendant_leaves[node] = self._leaves_below(node)

    def path_to_root(self, node: str) -> list[str]:
        path = [node]
        seen = {node}
        while node in self.parent and self.parent[node] not in seen:
            node = self.parent[node]
            path.append(node)
            seen.add(node)
        path.reverse()
        return path

    def root_child_anchor(self, node: str) -> str:
        path = self.path_to_root(node)
        if not path:
            return node
        if len(path) <= 1:
            return path[0]
        return path[1]

    def segment_anchor(self, node: str) -> str:
        path = self.path_to_root(node)
        if len(path) <= 1:
            return path[0] if path else node
        anchor = path[1]
        for prev, cur in zip(path[:-1], path[1:]):
            if prev in self.roots or len(self.children.get(prev, [])) > 1:
                anchor = cur
        return anchor

    def nearest_leaf_anchor(self, node: str) -> str:
        leaves = self.descendant_leaves.get(node) or [node]
        if node in leaves:
            return node
        # Choose the closest descendant leaf by BFS distance, with lexical tie-break.
        q: deque[tuple[str, int]] = deque([(node, 0)])
        seen = {node}
        best: tuple[int, str] | None = None
        leaf_set = set(leaves)
        while q:
            cur, dist = q.popleft()
            if cur in leaf_set:
                cand = (dist, cur)
                if best is None or cand < best:
                    best = cand
                continue
            for child in self.children.get(cur, []):
                if child not in seen:
                    seen.add(child)
                    q.append((child, dist + 1))
        return best[1] if best else sorted(leaves)[0]

    def root_of(self, node: str) -> str:
        path = self.path_to_root(node)
        return path[0] if path else node

    def _leaves_below(self, node: str) -> list[str]:
        leaves: list[str] = []
        stack = [node]
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            kids = self.children.get(cur, [])
            if not kids:
                leaves.append(cur)
            else:
                stack.extend(kids)
        return sorted(leaves)

    def compressed_edges(self, anchors: set[str]) -> list[list[str]]:
        out: set[tuple[str, str]] = set()
        for anchor in anchors:
            if anchor not in self.nodes:
                continue
            cur = anchor
            while cur in self.parent:
                par = self.parent[cur]
                if par in anchors:
                    out.add((par, anchor))
                    break
                cur = par
        return [[a, b] for a, b in sorted(out)]


def transform_record(record: dict, mode: str) -> dict:
    roots = [str(x) for x in record.get("roots", [])]
    edges = [[str(a), str(b)] for a, b in record.get("tree_edges", [])]
    idx = ForestIndex(roots, edges)

    if mode == "original_clone":
        new_branch = [str(x) for x in record["branch"]]
        new_edges = edges
    elif mode == "root_child_branch":
        new_branch = [idx.root_child_anchor(str(x)) for x in record["branch"]]
        anchors = set(new_branch) | set(roots)
        new_edges = idx.compressed_edges(anchors)
    elif mode == "degree_segment_branch":
        new_branch = [idx.segment_anchor(str(x)) for x in record["branch"]]
        anchors = set(new_branch) | set(roots)
        new_edges = idx.compressed_edges(anchors)
    elif mode == "leaf_branch":
        new_branch = [idx.nearest_leaf_anchor(str(x)) for x in record["branch"]]
        anchors = set(new_branch) | set(roots)
        new_edges = idx.compressed_edges(anchors)
    else:
        raise ValueError(mode)

    new_record = dict(record)
    new_record["method"] = f"{BASE_METHOD}_{mode}"
    new_record["branch"] = [str(x) for x in new_branch]
    new_record["tree_edges"] = new_edges
    return new_record


def decode(value: object) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)

def read_marker_progression(dataset: str) -> list[float]:
    import h5py
    import numpy as np
    from scipy import sparse

    path = KIT / "datasets_multiroot" / f"{dataset}.h5ad"
    with h5py.File(path, "r") as h5:
        var = h5["var"]
        genes = [decode(x) for x in var["_index"][()]]
        gene_to_idx = {gene: i for i, gene in enumerate(genes)}
        early = [decode(x) for x in h5["uns"]["early_markers"][()]]
        late = [decode(x) for x in h5["uns"]["late_markers"][()]]
        early_idx = [gene_to_idx[g] for g in early if g in gene_to_idx]
        late_idx = [gene_to_idx[g] for g in late if g in gene_to_idx]
        x_obj = h5["X"]
        if isinstance(x_obj, h5py.Group):
            shape = tuple(int(x) for x in x_obj.attrs["shape"])
            matrix = sparse.csr_matrix((x_obj["data"][()], x_obj["indices"][()], x_obj["indptr"][()]), shape=shape)
            early_score = np.asarray(matrix[:, early_idx].mean(axis=1)).ravel() if early_idx else np.zeros(shape[0])
            late_score = np.asarray(matrix[:, late_idx].mean(axis=1)).ravel() if late_idx else np.zeros(shape[0])
        else:
            matrix = np.asarray(x_obj[()], dtype=float)
            early_score = matrix[:, early_idx].mean(axis=1) if early_idx else np.zeros(matrix.shape[0])
            late_score = matrix[:, late_idx].mean(axis=1) if late_idx else np.zeros(matrix.shape[0])
    return normalize01((late_score - early_score).tolist())


def load_progression_by_dataset(records: list[tuple[Path, dict]]) -> dict[str, dict[str, object]]:
    import numpy as np

    contexts: dict[str, dict[str, object]] = {}
    for _, record in records:
        dataset = str(record["dataset"])
        if dataset in contexts:
            continue
        cell_progression = read_marker_progression(dataset)
        by_node: dict[str, list[float]] = {}
        for branch, value in zip(record["branch"], cell_progression):
            by_node.setdefault(str(branch), []).append(float(value))
        node_progression = {node: sum(values) / len(values) for node, values in by_node.items()}
        contexts[dataset] = {
            "cell_progression": normalize01(cell_progression),
            "node_progression": node_progression,
            "marker_progression_std": float(np.std(cell_progression)),
        }
    return contexts


def node_pt_from_cells(record: dict) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for branch, pt in zip(record["branch"], record["pseudotime"]):
        grouped.setdefault(str(branch), []).append(float(pt))
    return {node: sum(values) / len(values) for node, values in grouped.items()}


def tree_monotone_node_pt(
    roots: list[str],
    edges: list[list[str]],
    target: dict[str, float],
) -> dict[str, float]:
    children: dict[str, list[str]] = {}
    indeg: dict[str, int] = {}
    nodes = set(roots)
    for src, dst in edges:
        src = str(src)
        dst = str(dst)
        nodes.add(src)
        nodes.add(dst)
        children.setdefault(src, []).append(dst)
        children.setdefault(dst, [])
        indeg[dst] = indeg.get(dst, 0) + 1
        indeg.setdefault(src, indeg.get(src, 0))
    for root in roots:
        children.setdefault(root, [])
        indeg.setdefault(root, 0)

    out = {node: float(target.get(node, 0.0)) for node in nodes}
    queue = deque([node for node in nodes if indeg.get(node, 0) == 0])
    visited: set[str] = set()
    while queue:
        src = queue.popleft()
        visited.add(src)
        for dst in children.get(src, []):
            out[dst] = max(out[dst], out[src] + 1e-6)
            indeg[dst] -= 1
            if indeg[dst] == 0:
                queue.append(dst)
    values = normalize01([out.get(node, 0.0) for node in sorted(nodes)])
    return dict(zip(sorted(nodes), values))


def orient_progression(
    old_pt: list[float],
    progression: list[float],
    branches: list[str],
    roots: list[str],
    edges: list[list[str]],
    treewise: bool,
) -> list[float]:
    oriented = list(progression)
    groups: dict[str, list[int]] = {"__all__": list(range(len(old_pt)))}
    if treewise:
        idx = ForestIndex(roots, edges)
        groups = {}
        for i, branch in enumerate(branches):
            groups.setdefault(idx.root_of(str(branch)), []).append(i)
    for indices in groups.values():
        if len(indices) < 3:
            continue
        old_mean = sum(old_pt[i] for i in indices) / len(indices)
        prog_mean = sum(oriented[i] for i in indices) / len(indices)
        cov = sum((old_pt[i] - old_mean) * (oriented[i] - prog_mean) for i in indices)
        if cov < 0:
            for i in indices:
                oriented[i] = 1.0 - oriented[i]
    return normalize01(oriented)


def transform_pseudotime(record: dict, context: dict[str, object], mode: str) -> dict:
    old_pt = [float(x) for x in record["pseudotime"]]
    progression = list(context["cell_progression"])
    roots = [str(x) for x in record.get("roots", [])]
    edges = [[str(a), str(b)] for a, b in record.get("tree_edges", [])]
    treewise = "treewise" in mode

    # Align the progression axis to the existing root-distance axis without using truth.
    progression = orient_progression(
        old_pt,
        progression,
        [str(x) for x in record["branch"]],
        roots,
        edges,
        treewise=treewise,
    )

    if mode in {"pt_progression", "pt_treewise_progression"}:
        new_pt = progression
    elif mode.startswith("pt_blend") or mode.startswith("pt_treewise_blend"):
        prefix = "pt_treewise_blend" if mode.startswith("pt_treewise_blend") else "pt_blend"
        alpha = float(mode.replace(prefix, "")) / 100.0
        new_pt = normalize01([(1.0 - alpha) * a + alpha * b for a, b in zip(old_pt, progression)])
    elif mode.startswith("pt_monotone_blend"):
        alpha = float(mode.replace("pt_monotone_blend", "")) / 100.0
        node_old = node_pt_from_cells(record)
        node_prog = context["node_progression"]
        target = {}
        for node, value in node_old.items():
            prog = float(node_prog.get(node, value))
            target[node] = (1.0 - alpha) * float(value) + alpha * prog
        monotone = tree_monotone_node_pt(roots, edges, target)
        new_pt = [float(monotone.get(str(branch), pt)) for branch, pt in zip(record["branch"], old_pt)]
    else:
        raise ValueError(mode)

    new_record = dict(record)
    new_record["method"] = f"{BASE_METHOD}_{mode}"
    new_record["pseudotime"] = [float(x) for x in normalize01(new_pt)]
    return new_record


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    PRED_OUT.mkdir(parents=True)

    branch_modes = {
        "original_clone": "Unchanged baseline copied for same-run comparison.",
        "root_child_branch": "Cells are assigned to the first child below their root; tree edges are compressed to those legal anchor nodes.",
        "degree_segment_branch": "Cells are assigned to the child following the latest upstream root or branchpoint; degree-2 chains are collapsed into branch segments.",
        "leaf_branch": "Cells are assigned to the nearest downstream terminal node; tree edges are compressed to terminal anchors.",
    }
    records = load_records()
    for mode, note in branch_modes.items():
        method = f"{BASE_METHOD}_{mode}"
        method_dir = PRED_OUT / method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(
            json.dumps(metadata(method, note), indent=2), encoding="utf-8"
        )
        for src_path, record in records:
            out = transform_record(record, mode)
            (method_dir / src_path.name).write_text(json.dumps(out), encoding="utf-8")

    contexts = load_progression_by_dataset(records)
    pt_modes = {
        "pt_progression": "Replace root-distance pseudotime with the method's unsupervised local progression axis, orientation-aligned to tree distance.",
        "pt_treewise_progression": "Replace root-distance pseudotime with marker progression, orientation-aligned separately within each predicted tree.",
        "pt_blend25": "Blend 75% tree distance with 25% orientation-aligned local progression.",
        "pt_blend50": "Blend 50% tree distance with 50% orientation-aligned local progression.",
        "pt_blend75": "Blend 25% tree distance with 75% orientation-aligned local progression.",
        "pt_treewise_blend75": "Blend 25% tree distance with 75% marker progression, orientation-aligned separately within each predicted tree.",
        "pt_monotone_blend25": "Blend tree distance and local progression at node level, then enforce monotonicity on tree edges.",
        "pt_monotone_blend50": "Blend tree distance and local progression at node level, then enforce monotonicity on tree edges.",
        "pt_monotone_blend75": "Blend tree distance and local progression at node level, then enforce monotonicity on tree edges.",
    }
    for mode, note in pt_modes.items():
        method = f"{BASE_METHOD}_{mode}"
        method_dir = PRED_OUT / method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(
            json.dumps(metadata(method, note), indent=2), encoding="utf-8"
        )
        for src_path, record in records:
            out = transform_pseudotime(record, contexts[str(record["dataset"])], mode)
            (method_dir / src_path.name).write_text(json.dumps(out), encoding="utf-8")

    marker_std = {dataset: round(float(ctx["marker_progression_std"]), 4) for dataset, ctx in contexts.items()}
    (OUT / "marker_progression_summary.json").write_text(json.dumps(marker_std, indent=2), encoding="utf-8")
    print(f"wrote {len(branch_modes) + len(pt_modes)} candidate prediction directories under {PRED_OUT}")
    print(f"marker progression std: {marker_std}")


if __name__ == "__main__":
    main()
