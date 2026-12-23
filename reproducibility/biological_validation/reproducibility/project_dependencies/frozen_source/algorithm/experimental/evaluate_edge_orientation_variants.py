from __future__ import annotations

import json
import shutil
from pathlib import Path


OUT = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
BASE_FINAL_METHOD = "adaptive_sequential_causal_potential_msf_tree_internal_refined"
BASE_FINAL = OUT / "final_predictions" / BASE_FINAL_METHOD
PRED_OUT = OUT / "edge_orientation_candidates"


def load_records() -> list[tuple[Path, dict]]:
    return [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(BASE_FINAL.glob("*.json"))
        if path.name != "method_metadata.json"
    ]


def node_mean_pt(record: dict) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for branch, pt in zip(record["branch"], record["pseudotime"]):
        grouped.setdefault(str(branch), []).append(float(pt))
    return {node: sum(values) / len(values) for node, values in grouped.items()}


def orient_edges(record: dict, mode: str) -> dict:
    mean_pt = node_mean_pt(record)
    roots = {str(x) for x in record.get("roots", [])}
    out_edges: list[list[str]] = []
    for src, dst in record.get("tree_edges", []):
        src = str(src)
        dst = str(dst)
        ps = mean_pt.get(src, 0.0)
        pd = mean_pt.get(dst, 0.0)
        if mode == "pt_ascending_free":
            a, b = (src, dst) if ps <= pd else (dst, src)
        elif mode == "pt_descending_free":
            a, b = (src, dst) if ps >= pd else (dst, src)
        elif mode == "pt_ascending_root_guard":
            if src in roots:
                a, b = src, dst
            elif dst in roots:
                a, b = dst, src
            else:
                a, b = (src, dst) if ps <= pd else (dst, src)
        else:
            raise ValueError(mode)
        out_edges.append([a, b])
    out = dict(record)
    out["method"] = f"{BASE_FINAL_METHOD}_{mode}"
    out["tree_edges"] = out_edges
    return out


def metadata(method: str, mode: str) -> dict:
    return {
        "method_name": method,
        "method_version": "edge-orientation-ablation-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": f"Edge orientation ablation mode={mode}; tests whether refined pseudotime can orient native edges.",
    }


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    PRED_OUT.mkdir(parents=True)
    modes = ["pt_ascending_free", "pt_descending_free", "pt_ascending_root_guard"]
    records = load_records()
    for mode in modes:
        method = f"{BASE_FINAL_METHOD}_{mode}"
        method_dir = PRED_OUT / method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(json.dumps(metadata(method, mode), indent=2), encoding="utf-8")
        for src_path, record in records:
            (method_dir / src_path.name).write_text(json.dumps(orient_edges(record, mode)), encoding="utf-8")
    print(f"wrote {len(modes)} edge orientation candidates to {PRED_OUT}")


if __name__ == "__main__":
    main()
