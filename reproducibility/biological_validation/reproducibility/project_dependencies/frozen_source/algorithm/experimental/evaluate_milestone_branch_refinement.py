from __future__ import annotations

import json
import math
import shutil
from pathlib import Path


OUT = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
BASE_FINAL_METHOD = "adaptive_sequential_causal_potential_msf_tree_internal_refined"
BASE_FINAL = OUT / "final_predictions" / BASE_FINAL_METHOD
PRED_OUT = OUT / "milestone_branch_candidates"


def load_records() -> list[tuple[Path, dict]]:
    records: list[tuple[Path, dict]] = []
    for path in sorted(BASE_FINAL.glob("*.json")):
        if path.name == "method_metadata.json":
            continue
        records.append((path, json.loads(path.read_text(encoding="utf-8"))))
    return records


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


def choose_k(n: int, mode: str) -> int:
    if mode == "milestone_bins_min50":
        return max(2, min(12, round(n / 50) + 1))
    if mode == "milestone_bins_min70":
        return max(2, min(12, round(n / 70) + 1))
    if mode == "milestone_bins_min90":
        return max(2, min(12, round(n / 90) + 1))
    if mode == "milestone_bins_sqrt":
        return max(2, min(12, round(math.sqrt(n) / 2.5)))
    if mode == "milestone_bins_lowres":
        return max(2, min(8, round(n / 120) + 2))
    raise ValueError(mode)


def anchor_for_bin(indices: list[int], branches: list[str], pt: list[float], used: set[str]) -> str:
    if not indices:
        raise ValueError("empty bin")
    median_pt = sorted(pt[i] for i in indices)[len(indices) // 2]
    candidates = []
    for branch in sorted({str(branches[i]) for i in indices}):
        vals = [pt[i] for i in indices if str(branches[i]) == branch]
        count = len(vals)
        mean = sum(vals) / count
        candidates.append((branch in used, abs(mean - median_pt), -count, branch))
    candidates.sort()
    return candidates[0][3]


def transform(record: dict, mode: str) -> dict:
    roots = [str(x) for x in record.get("roots", [])]
    old_edges = [[str(a), str(b)] for a, b in record.get("tree_edges", [])]
    old_branch = [str(x) for x in record["branch"]]
    pt = [float(x) for x in record["pseudotime"]]
    origins = predicted_origins(old_branch, roots, old_edges)

    new_branch = list(old_branch)
    new_edges: set[tuple[str, str]] = set()
    summary: list[dict[str, object]] = []

    for root in roots:
        group = [i for i, origin in enumerate(origins) if origin == root]
        if len(group) < 10:
            continue
        group.sort(key=lambda i: (pt[i], old_branch[i], i))
        k = min(choose_k(len(group), mode), len(group))
        bins = []
        for b in range(k):
            start = round(b * len(group) / k)
            end = round((b + 1) * len(group) / k)
            if end > start:
                bins.append(group[start:end])

        anchors: list[str] = []
        used: set[str] = set()
        for indices in bins:
            anchor = anchor_for_bin(indices, old_branch, pt, used)
            used.add(anchor)
            anchors.append(anchor)
            for i in indices:
                new_branch[i] = anchor

        chain = [root] + [a for a in anchors if a != root]
        dedup_chain: list[str] = []
        for node in chain:
            if not dedup_chain or dedup_chain[-1] != node:
                dedup_chain.append(node)
        for src, dst in zip(dedup_chain[:-1], dedup_chain[1:]):
            if src != dst:
                new_edges.add((src, dst))
        summary.append({"root": root, "n_cells": len(group), "k_milestones": len(anchors), "anchors": "|".join(anchors)})

    out = dict(record)
    out["method"] = f"{BASE_FINAL_METHOD}_{mode}"
    out["branch"] = new_branch
    out["tree_edges"] = [[a, b] for a, b in sorted(new_edges)]
    out["_milestone_summary"] = summary
    return out


def metadata(method: str, mode: str) -> dict:
    return {
        "method_name": method,
        "method_version": "milestone-branch-refinement-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": (
            f"Milestone branch refinement mode={mode}. Roots and pseudotime inherited from "
            f"{BASE_FINAL_METHOD}; branch labels are quantile milestones along refined "
            "pseudotime within each predicted tree, anchored to native tree nodes."
        ),
    }


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    PRED_OUT.mkdir(parents=True)
    modes = [
        "milestone_bins_min50",
        "milestone_bins_min70",
        "milestone_bins_min90",
        "milestone_bins_sqrt",
        "milestone_bins_lowres",
    ]
    records = load_records()
    for mode in modes:
        method = f"{BASE_FINAL_METHOD}_{mode}"
        method_dir = PRED_OUT / method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(json.dumps(metadata(method, mode), indent=2), encoding="utf-8")
        summaries = []
        for src_path, record in records:
            out = transform(record, mode)
            summaries.extend({"dataset": out["dataset"], **row} for row in out.pop("_milestone_summary"))
            (method_dir / src_path.name).write_text(json.dumps(out), encoding="utf-8")
        lines = ["dataset,root,n_cells,k_milestones,anchors"]
        for row in summaries:
            lines.append(",".join(str(row[key]) for key in ["dataset", "root", "n_cells", "k_milestones", "anchors"]))
        (method_dir / "milestone_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(modes)} milestone branch candidates to {PRED_OUT}")


if __name__ == "__main__":
    main()
