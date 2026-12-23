"""Verify deposited inputs and the structure of the principal result tables."""
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    inputs = rows("data/input_manifest.csv")
    for row in inputs:
        path = ROOT / row["path"]
        assert path.stat().st_size == int(row["bytes"]), path
        with path.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == row["sha256"], path

    base = Path("results/breast_morph")
    forests = rows(base / "FULL_RECONSTRUCTION_AUDIT.csv")
    assert len(forests) == 36
    for row in forests:
        folder = base / "ensembles" / row["count_view"] / f"{row['root_id']}_{row['identity']}"
        nodes = rows(folder / "FULL_STATE_NODES.csv")
        edges = rows(folder / "FULL_STATE_EDGES.csv")
        ids = {node["node_id"] for node in nodes}
        assert len(ids) == len(nodes) == int(row["n_units"]), folder
        parents = {edge["target"]: edge["source"] for edge in edges}
        assert len(parents) == len(edges) == len(ids) - int(row["n_root_state_units"]), folder
        assert set(parents) | set(parents.values()) <= ids, folder
        reached = ids - set(parents)
        for node in ids:
            path = set()
            while node not in reached:
                assert node not in path, folder
                path.add(node)
                node = parents[node]
            reached.update(path)

    tests = rows(base / "programme_holdout/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv")
    keys = ("panel", "root_id", "identity", "count_view", "method")
    assert len(tests) == len({tuple(row[k] for k in keys) for row in tests}) == 2448

    cases = rows("benchmark/cross_tree_relations/analysis/completeness_audit.csv")
    assert len(cases) == len({row["case_id"] for row in cases}) == 600
    assert all(row["status"] == "COMPLETE" for row in cases)
    print(f"Verified {len(inputs)} input checksums, 36 forests, 2,448 programme test keys and 600 formal case records.")


if __name__ == "__main__":
    main()
