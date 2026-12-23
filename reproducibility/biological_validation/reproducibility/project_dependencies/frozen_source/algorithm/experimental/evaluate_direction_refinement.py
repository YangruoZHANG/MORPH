from __future__ import annotations

import json
import shutil
from pathlib import Path


OUT = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
BASE_FINAL_METHOD = "adaptive_sequential_causal_potential_msf_tree_internal_refined"
BASE_FINAL = OUT / "final_predictions" / BASE_FINAL_METHOD
PRED_OUT = OUT / "direction_candidates"


def load_records() -> list[tuple[Path, dict]]:
    return [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(BASE_FINAL.glob("*.json"))
        if path.name != "method_metadata.json"
    ]


def predicted_origins(branches: list[str], roots: list[str], edges: list[list[str]]) -> list[str]:
    parent = {str(dst): str(src) for src, dst in edges}
    root_set = {str(x) for x in roots}
    out: list[str] = []
    for branch in branches:
        cur = str(branch)
        seen = {cur}
        while cur not in root_set and cur in parent and parent[cur] not in seen:
            cur = parent[cur]
            seen.add(cur)
        out.append(cur if cur in root_set else "__noroot__")
    return out


def node_mean_pt(record: dict) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for branch, pt in zip(record["branch"], record["pseudotime"]):
        grouped.setdefault(str(branch), []).append(float(pt))
    return {node: sum(values) / len(values) for node, values in grouped.items()}


def chain_by_pt(record: dict, sparse: bool) -> dict:
    roots = [str(x) for x in record.get("roots", [])]
    branches = [str(x) for x in record["branch"]]
    origins = predicted_origins(branches, roots, [[str(a), str(b)] for a, b in record.get("tree_edges", [])])
    mean_pt = node_mean_pt(record)
    edges: set[tuple[str, str]] = set()
    for root in roots:
        nodes = sorted(
            {branch for branch, origin in zip(branches, origins) if origin == root},
            key=lambda node: (mean_pt.get(node, 0.0), node),
        )
        if root in nodes:
            nodes.remove(root)
        chain = [root] + nodes
        if sparse:
            # Keep fewer direction-bearing edges by linking pseudotime quantile anchors.
            if len(nodes) > 8:
                step = max(1, round(len(nodes) / 8))
                anchors = nodes[::step]
                if nodes[-1] not in anchors:
                    anchors.append(nodes[-1])
                chain = [root] + anchors
                # Attach skipped nodes to nearest previous anchor so origin assignment remains valid.
                anchor_set = set(anchors)
                prev = root
                for node in nodes:
                    if node in anchor_set:
                        prev = node
                    elif node != prev:
                        edges.add((prev, node))
        for src, dst in zip(chain[:-1], chain[1:]):
            if src != dst:
                edges.add((src, dst))
    out = dict(record)
    suffix = "dir_sparse_pt_chain" if sparse else "dir_full_pt_chain"
    out["method"] = f"{BASE_FINAL_METHOD}_{suffix}"
    out["tree_edges"] = [[a, b] for a, b in sorted(edges)]
    return out


def metadata(method: str, note: str) -> dict:
    return {
        "method_name": method,
        "method_version": "direction-refinement-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": note,
    }


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    PRED_OUT.mkdir(parents=True)
    records = load_records()
    modes = {
        "dir_full_pt_chain": (False, "Direction candidate: keep roots/branches/pseudotime but report each predicted tree as a pseudotime-sorted node chain."),
        "dir_sparse_pt_chain": (True, "Direction candidate: pseudotime-sorted anchor chain with skipped nodes attached to nearest anchor."),
    }
    for suffix, (sparse, note) in modes.items():
        method = f"{BASE_FINAL_METHOD}_{suffix}"
        method_dir = PRED_OUT / method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(json.dumps(metadata(method, note), indent=2), encoding="utf-8")
        for src_path, record in records:
            out = chain_by_pt(record, sparse=sparse)
            (method_dir / src_path.name).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {len(modes)} direction candidates to {PRED_OUT}")


if __name__ == "__main__":
    main()
