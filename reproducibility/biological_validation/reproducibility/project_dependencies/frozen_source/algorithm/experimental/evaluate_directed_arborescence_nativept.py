from __future__ import annotations

import json
import shutil
from pathlib import Path

from evaluate_directed_arborescence_method import (
    BASE_FINAL,
    BASE_FINAL_METHOD,
    OUT,
    build_group_edges,
    load_dataset_arrays,
    node_table,
    predicted_origins,
)


ORIGINAL_METHOD = "adaptive_sequential_causal_potential_msf_original_clone"
ORIGINAL_PRED = OUT / "predictions" / ORIGINAL_METHOD
PRED_OUT = OUT / "directed_arborescence_nativept_candidates"


def load_records() -> list[tuple[Path, dict, dict]]:
    records = []
    for path in sorted(BASE_FINAL.glob("*.json")):
        if path.name == "method_metadata.json":
            continue
        final = json.loads(path.read_text(encoding="utf-8"))
        original = json.loads((ORIGINAL_PRED / path.name).read_text(encoding="utf-8"))
        records.append((path, final, original))
    return records


def transform(final_record: dict, direction_record: dict, *, w_dir: float, k_parent: int | None, arrays) -> dict:
    roots = [str(x) for x in final_record.get("roots", [])]
    old_branch = [str(x) for x in final_record["branch"]]
    old_edges = [[str(a), str(b)] for a, b in final_record.get("tree_edges", [])]
    origins = predicted_origins(old_branch, roots, old_edges)

    # Use native root-distance pseudotime only for selecting directed edges;
    # keep refined marker pseudotime in the final output.
    direction_shadow = dict(final_record)
    direction_shadow["pseudotime"] = direction_record["pseudotime"]
    spatial, expr = arrays
    table = node_table(direction_shadow, spatial, expr)

    new_edges = []
    for root in roots:
        group_nodes = sorted({branch for branch, origin in zip(old_branch, origins) if origin == root} | {root})
        new_edges.extend(build_group_edges(root, group_nodes, table, w_dir=w_dir, k_parent=k_parent))
    out = dict(final_record)
    k_label = "all" if k_parent is None else str(k_parent)
    out["method"] = f"{BASE_FINAL_METHOD}_directed_arbo_nativept_w{int(w_dir * 100):02d}_k{k_label}"
    out["tree_edges"] = [[a, b] for a, b in sorted(set(new_edges))]
    return out


def metadata(method: str, w_dir: float, k_parent: int | None) -> dict:
    return {
        "method_name": method,
        "method_version": "root-constrained-directed-arborescence-nativept-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": (
            "Root-constrained directed arborescence. Edge selection uses native root-distance "
            f"pseudotime for direction cost w_dir={w_dir}, k_parent={k_parent}; output "
            "pseudotime remains marker-refined."
        ),
    }


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    PRED_OUT.mkdir(parents=True)
    records = load_records()
    arrays_by_dataset = {str(final["dataset"]): load_dataset_arrays(str(final["dataset"])) for _, final, _ in records}
    configs = [(0.05, 8), (0.10, 8), (0.20, 8), (0.35, 8), (0.20, 12), (0.35, 12), (0.20, None)]
    for w_dir, k_parent in configs:
        method = f"{BASE_FINAL_METHOD}_directed_arbo_nativept_w{int(w_dir * 100):02d}_k{'all' if k_parent is None else k_parent}"
        method_dir = PRED_OUT / method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(json.dumps(metadata(method, w_dir, k_parent), indent=2), encoding="utf-8")
        for src_path, final, original in records:
            out = transform(final, original, w_dir=w_dir, k_parent=k_parent, arrays=arrays_by_dataset[str(final["dataset"])])
            (method_dir / src_path.name).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {len(configs)} native-pt directed arborescence candidates to {PRED_OUT}")


if __name__ == "__main__":
    main()
