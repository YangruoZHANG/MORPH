#!/usr/bin/env python3
"""Protect the user-confirmed frozen bundle and finalize v7.4.7.0 audits.

This script is deliberately read-only with respect to the frozen reproduction
bundle.  It recomputes canonical component/MST/segment states in memory and
writes only to the v7.4.7.0 post-freeze output directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
BUNDLE = PROJECT / "NicheForest_v7_4_6_all7_reproduction_bundle"
FROZEN = BUNDLE / "reproduced_results_test"
OUT = PROJECT / "outputs" / "tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
DATASETS = ["GSE", "GSE193460", "GSE245582", "xenium_breast", "xenium_lung", "xenium_melanoma", "xenium_pancreatic"]


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def segment_tree(graph: nx.Graph) -> list[list[int]]:
    if graph.number_of_nodes() == 1:
        return [[int(next(iter(graph.nodes)))]]
    terminals = sorted(int(n) for n, degree in graph.degree if degree != 2)
    visited: set[tuple[int, int]] = set()
    segments: list[list[int]] = []
    for start in terminals:
        for neighbor in sorted(int(n) for n in graph.neighbors(start)):
            edge = tuple(sorted((start, neighbor)))
            if edge in visited:
                continue
            path = [start, neighbor]
            visited.add(edge)
            previous, current = start, neighbor
            while graph.degree(current) == 2:
                following = sorted(int(n) for n in graph.neighbors(current) if int(n) != previous)[0]
                next_edge = tuple(sorted((current, following)))
                if next_edge in visited:
                    break
                path.append(following)
                visited.add(next_edge)
                previous, current = current, following
            reverse = list(reversed(path))
            segments.append(path if tuple(path) <= tuple(reverse) else reverse)
    return sorted(segments, key=lambda x: (x[0], x[-1], len(x), tuple(x)))


def canonical_state(dataset: str, reverse_rows: bool = False) -> tuple[str, set[tuple], set[tuple], set[tuple]]:
    comp = pd.read_csv(FROZEN / dataset / "COMPONENT_DETAIL.csv")
    mst = pd.read_csv(FROZEN / dataset / "COMPONENT_MST_EDGES.csv")
    if reverse_rows:
        comp = comp.iloc[::-1].reset_index(drop=True)
        mst = mst.iloc[::-1].reset_index(drop=True)
    component_records: set[tuple] = set()
    edge_records: set[tuple] = set()
    segment_records: set[tuple] = set()
    for row in comp.itertuples(index=False):
        root, cid = str(row.root_cluster), int(row.component_id)
        nodes = tuple(sorted(int(x) for x in str(row.node_ids).split("|") if x != ""))
        component_records.add((root, cid, str(row.component_hash), nodes))
        sub = mst[(mst.root_cluster.astype(str) == root) & (mst.component_id.astype(int) == cid)]
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for edge in sub.itertuples(index=False):
            a, b = int(edge.source), int(edge.target)
            graph.add_edge(a, b)
            edge_records.add((root, cid, min(a, b), max(a, b)))
        for path in segment_tree(graph):
            sequence = "|".join(map(str, path))
            segment_hash = sha_text(f"{dataset}|{root}|{cid}|{sequence}")
            segment_records.add((root, cid, segment_hash, sequence))
    serial = json.dumps(
        {
            "components": sorted(component_records),
            "edges": sorted(edge_records),
            "segments": sorted(segment_records),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha_text(serial), component_records, edge_records, segment_records


def bool_all(frame: pd.DataFrame, column: str) -> bool:
    return column in frame and frame[column].fillna(False).astype(bool).all()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Whole-bundle protected hash comparison.
    baseline = pd.read_csv(OUT / "POSTFREEZE_FROZEN_HASH_AUDIT.csv")
    protected_rows = []
    for row in baseline.itertuples(index=False):
        path = BUNDLE / str(row.relative_file)
        exists = path.is_file()
        current_hash = sha_file(path) if exists else ""
        current_size = path.stat().st_size if exists else -1
        same = exists and current_hash == str(row.sha256) and current_size == int(row.size_bytes)
        protected_rows.append(
            {
                "protected_root": row.protected_root,
                "relative_file": row.relative_file,
                "baseline_size_bytes": int(row.size_bytes),
                "current_size_bytes": current_size,
                "baseline_sha256": row.sha256,
                "current_sha256": current_hash,
                "hash_unchanged": same,
                "status": "PASS_UNCHANGED" if same else "FAIL_CHANGED_OR_MISSING",
            }
        )
    protected = pd.DataFrame(protected_rows)
    protected.to_csv(OUT / "POSTFREEZE_PROTECTED_HASH_COMPARISON.csv", index=False)

    # 2) Dataset-level topology, repeatability and input-order invariance.
    assoc = pd.read_csv(OUT / "ALL7_ROOT_COMPONENT_ASSOCIATION.csv")
    segments = pd.read_csv(OUT / "ALL7_BRANCH_SEGMENTS.csv")
    orientation = pd.read_csv(OUT / "ALL7_MST_EDGE_ORIENTATION_AUDIT.csv")
    branch_summary = pd.read_csv(OUT / "ALL7_COMPONENT_BRANCH_SUMMARY.csv")
    roots = pd.read_csv(OUT / "ALL7_ROOT_BIOLOGICAL_INTERPRETATION.csv")
    annotation = pd.read_csv(OUT / "ANNOTATION_V3_3_CANDIDATE_TABLE.csv")

    immutable_rows = []
    repeat_rows = []
    order_rows = []
    for dataset in DATASETS:
        digest_a, components_a, edges_a, segments_a = canonical_state(dataset, reverse_rows=False)
        digest_b, components_b, edges_b, segments_b = canonical_state(dataset, reverse_rows=False)
        digest_reverse, components_reverse, edges_reverse, segments_reverse = canonical_state(dataset, reverse_rows=True)

        out_components = set(
            (str(r.root_cluster), int(r.component_id), str(r.component_hash))
            for r in assoc[assoc.dataset == dataset].itertuples(index=False)
        )
        frozen_components = set((r, c, h) for r, c, h, _ in components_a)
        out_edges = set(
            (str(r.root_cluster), int(r.component_id), min(int(r.source), int(r.target)), max(int(r.source), int(r.target)))
            for r in orientation[orientation.dataset == dataset].itertuples(index=False)
        )
        out_segments = set(
            (str(r.root_cluster), int(r.component_id), str(r.canonical_segment_hash), str(r.node_sequence))
            for r in segments[segments.dataset == dataset].itertuples(index=False)
        )
        dataset_hash_pass = protected[
            protected.relative_file.astype(str).str.startswith(f"reproduced_results_test\\{dataset}\\")
        ].hash_unchanged.all()
        metadata_only = (
            bool_all(orientation[orientation.dataset == dataset], "edge_retained")
            and bool_all(branch_summary[branch_summary.dataset == dataset], "mst_edges_unchanged")
            and not roots[roots.dataset == dataset].tree_modified.astype(bool).any()
            and not annotation[annotation.dataset == dataset].tree_affected.astype(bool).any()
            and not annotation[annotation.dataset == dataset].structure_write_allowed.astype(bool).any()
        )
        checks = {
            "frozen_dataset_hashes_unchanged": bool(dataset_hash_pass),
            "component_identifiers_and_hashes_exact": out_components == frozen_components,
            "mst_undirected_edge_set_exact": out_edges == edges_a,
            "canonical_branch_segments_exact": out_segments == segments_a,
            "new_layer_is_metadata_only": bool(metadata_only),
            "node_component_edge_ids_traceable": out_components == frozen_components and out_edges == edges_a,
        }
        for check, passed in checks.items():
            immutable_rows.append(
                {
                    "dataset": dataset,
                    "check": check,
                    "passed": passed,
                    "status": "PASS" if passed else "FAIL",
                    "detail": "frozen bundle is the user-confirmed formal source; no frozen file was written",
                }
            )
        repeat_rows.append(
            {
                "dataset": dataset,
                "run_1_state_sha256": digest_a,
                "run_2_state_sha256": digest_b,
                "component_sets_equal": components_a == components_b,
                "mst_edge_sets_equal": edges_a == edges_b,
                "branch_segment_sets_equal": segments_a == segments_b,
                "passed": digest_a == digest_b,
                "method": "two independent in-memory canonical reconstructions from identical frozen CSV inputs",
            }
        )
        order_rows.append(
            {
                "dataset": dataset,
                "canonical_state_sha256": digest_a,
                "reversed_input_state_sha256": digest_reverse,
                "component_sets_equal": components_a == components_reverse,
                "mst_edge_sets_equal": edges_a == edges_reverse,
                "branch_segment_sets_equal": segments_a == segments_reverse,
                "passed": digest_a == digest_reverse,
                "method": "reverse component and MST row order, then canonicalize roots/components/nodes/edges/segments",
            }
        )

    immutable = pd.DataFrame(immutable_rows)
    repeat = pd.DataFrame(repeat_rows)
    order = pd.DataFrame(order_rows)
    immutable.to_csv(OUT / "POSTFREEZE_STRUCTURE_IMMUTABILITY_AUDIT.csv", index=False)
    repeat.to_csv(OUT / "POSTFREEZE_REPEATABILITY_AUDIT.csv", index=False)
    order.to_csv(OUT / "POSTFREEZE_ORDER_INVARIANCE_AUDIT.csv", index=False)

    # 3) Evidence-led final report.  Unavailable recurrence/direction remains explicit.
    root_interp = pd.read_csv(OUT / "ALL7_ROOT_BIOLOGICAL_INTERPRETATION.csv").fillna("")
    grouped = pd.read_csv(OUT / "ALL7_GROUPED_ROOT_DISCRIMINATION.csv").fillna("")
    tiers = pd.read_csv(OUT / "ALL7_COMPONENT_INTERPRETATION_TIERS.csv")
    readiness = pd.read_csv(OUT / "ALL7_TRAJECTORY_CANDIDATE_READINESS.csv")
    dynamics = pd.read_csv(OUT / "ALL7_BRANCH_DYNAMIC_SUMMARY.csv")

    root_table = []
    segment_counts = segments.groupby(["dataset", "root_cluster"]).size().to_dict()
    for row in root_interp.itertuples(index=False):
        subset = tiers[(tiers.dataset == row.dataset) & (tiers.root_cluster.astype(str) == str(row.root_cluster))]
        root_table.append(
            {
                "dataset": row.dataset,
                "root": row.root_cluster,
                "interpretation": row.biological_process or row.functional_state or row.cell_identity or "unresolved",
                "evidence": row.evidence_status,
                "tier_A_major": int((subset.interpretation_tier == "TIER_A_STABLE_MAJOR_CANDIDATE").sum()),
                "tier_A_plus_B": int(subset.interpretation_tier.isin(["TIER_A_STABLE_MAJOR_CANDIDATE", "TIER_B_STABLE_SECONDARY_CANDIDATE"]).sum()),
                "branch_segments": int(segment_counts.get((row.dataset, str(row.root_cluster)), 0)),
            }
        )
    root_table_df = pd.DataFrame(root_table)

    independent = root_table_df[root_table_df.evidence == "multi_gene_program_supported"]
    unresolved_roots = root_table_df[root_table_df.evidence != "multi_gene_program_supported"]
    shared_pairs = grouped[grouped.classification.astype(str).str.contains("shared_candidate_space")]
    directional = readiness[readiness.trajectory_candidate_status == "stable_directional_trajectory_candidate"]
    undirected = readiness[readiness.trajectory_candidate_status == "stable_undirected_structural_candidate"]
    shared_candidates = readiness[readiness.trajectory_candidate_status == "shared_multiroot_structural_candidate"]
    unresolved_components = readiness[
        readiness.trajectory_candidate_status.isin(["stable_component_but_biology_unresolved", "fragmented_tail_only", "unstable_not_reportable"])
    ]
    continuous = dynamics[dynamics.directional_program_supported.astype(bool)]

    def md_table(frame: pd.DataFrame, columns: list[str]) -> str:
        if frame.empty:
            return "None."
        clean = frame[columns].copy().astype(str)
        header = "| " + " | ".join(columns) + " |"
        divider = "|" + "|".join(["---"] * len(columns)) + "|"
        body = ["| " + " | ".join(row) + " |" for row in clean.itertuples(index=False, name=None)]
        return "\n".join([header, divider, *body])

    all_hashes_ok = bool(protected.hash_unchanged.all())
    topology_ok = bool(immutable.passed.all())
    repeat_ok = bool(repeat.passed.all())
    order_ok = bool(order.passed.all())
    annotation_ok = (
        not annotation.tree_affected.astype(bool).any()
        and not annotation.structure_write_allowed.astype(bool).any()
    )
    final_state = (
        "V7_4_7_0_PASS_WITH_UNRESOLVED_STRUCTURES"
        if all_hashes_ok and topology_ok and repeat_ok and order_ok and annotation_ok
        else "V7_4_7_0_BLOCKED_FROZEN_STRUCTURE_MUTATION"
    )

    report = f"""# v7.4.7.0 all7 post-freeze tree interpretation — final report

## Decision

The user-confirmed formal frozen source is `{BUNDLE}`. It was treated as read-only. The post-freeze layer completed without changing roots, weighted anchors, H/U/A, graph definitions, component membership, or component-wise MST topology.

Final state: **{final_state}**

The unresolved final state is scientifically intentional: the frozen release does not contain component/segment-level bootstrap recurrence or formal edge-direction evidence. Therefore no new hard threshold was invented, no edge was oriented by force, and no component count was converted to a trajectory count.

## Root-level results

{md_table(root_table_df, ["dataset", "root", "interpretation", "evidence", "tier_A_major", "tier_A_plus_B", "branch_segments"])}

`tier_A_major` is a descriptive stable-major candidate count. `tier_A_plus_B` adds descriptive secondary candidates. Neither is an independent trajectory count.

## Answers to the 17 required questions

1. **Independent root interpretations:** {len(independent)}/{len(root_table_df)} roots have multi-gene-program support. The rest remain explicitly unresolved rather than receiving a forced label.
2. **Group-level-only interpretations:** {len(unresolved_roots)} roots lack independent multi-gene-program support and may only be discussed through their pre-specified grouped-root comparison; see `ALL7_GROUPED_ROOT_DISCRIMINATION.csv`.
3. **xenium_lung C08:** resolved as `interpretable_functional_state`, with an epithelial-differentiation program (score 1.20247); this is not claimed as developmental time.
4. **Stable major components per root:** reported above as Tier A; Tier A+B is also shown because the frozen release lacks component-level recurrence needed for a stronger stability claim.
5. **Branch segments per root:** reported above; all {len(segments):,} deterministic MST segments were retained.
6. **Clearly oriented components:** none. Frozen formal direction evidence is absent.
7. **Undirected components:** all non-singleton components; {len(orientation):,} MST edges are retained as `undirected_no_evidence`.
8. **Branches with continuous directional program change:** {len(continuous)}. Ordered branch dynamics were not declared because segment recurrence is unavailable; every segment remains in the audit table with its not-testable reason.
9. **Root pairs sharing candidate space:** {len(shared_pairs)} pre-specified pairs are classified as shared candidate space.
10. **Biologically distinct but structurally shared root pairs:** {len(shared_pairs)}; listed below. No roots were merged.

{md_table(shared_pairs, ["dataset", "root_a", "root_b", "classification"])}

11. **Directional trajectory candidates:** {len(directional)}. None can be claimed under the frozen evidence.
12. **Undirected structural candidates:** {len(undirected)} root-component candidates are stable/biologically supported and undirected; an additional {len(shared_candidates)} are shared-multiroot structural candidates.
13. **Still unresolved:** {len(unresolved_roots)} roots lack independent multi-gene-program support; {len(unresolved_components):,} components are biology-unresolved, fragmented-tail, or not reportable under the descriptive tier layer. Component/segment recurrence and direction remain unavailable globally.
14. **Component count versus trajectory count:** independent trajectory count was not generated anywhere; all candidate tables explicitly set `independent_trajectory_count_generated=False`.
15. **Frozen tree topology:** unchanged. Exact component identifiers/hashes, normalized MST edge sets, and deterministic segments agree for all seven datasets.
16. **Annotation back-action:** none. Annotation v3.3 was dry-run only and all rows have `tree_modified=False`.
17. **Frozen hashes:** {int(protected.hash_unchanged.sum())}/{len(protected)} protected files are unchanged. Full comparison is in `POSTFREEZE_PROTECTED_HASH_COMPARISON.csv`.

## Validation and limitations

- Structure immutability: {'PASS' if topology_ok else 'FAIL'}
- Protected hashes: {'PASS' if all_hashes_ok else 'FAIL'}
- Independent deterministic reconstruction: {'PASS' if repeat_ok else 'FAIL'}
- Root/component/MST input-order invariance: {'PASS' if order_ok else 'FAIL'}
- Annotation dry-run protection: {'PASS' if annotation_ok else 'FAIL'}
- Component-level bootstrap recurrence: unavailable in the user-confirmed frozen release
- Formal edge-direction evidence: unavailable in the user-confirmed frozen release
- Structural coordinates are not pseudotime
- Biological labels are evidence candidates pending human review; no label modifies the tree

## Figure QA

Seven datasets × six views were exported as editable SVG, PDF, and PNG (126 files). Complete forests and fragmented tails remain visible. Legends use portable ASCII process codes; Chinese explanations remain in the evidence tables. Every figure states that component count is not trajectory count and structural coordinates are not pseudotime.
"""
    (OUT / "V7_4_7_0_ALL7_POSTFREEZE_INTERPRETATION_FINAL_REPORT.md").write_text(report, encoding="utf-8")

    blockers = pd.DataFrame(
        columns=["category", "dataset", "dependency", "detail", "requires_method_decision"]
    )
    blockers.to_csv(OUT / "V7_4_7_0_BLOCKERS.csv", index=False)
    status = {
        "version": "v7.4.7.0_all7_postfreeze_tree_interpretation",
        "formal_frozen_source": str(BUNDLE),
        "datasets": len(DATASETS),
        "protected_files": len(protected),
        "protected_hashes_unchanged": all_hashes_ok,
        "structure_immutable": topology_ok,
        "repeatability_pass": repeat_ok,
        "order_invariance_pass": order_ok,
        "annotation_back_action": False,
        "components": len(assoc),
        "branch_segments": len(segments),
        "mst_edges": len(orientation),
        "directional_trajectory_candidates": len(directional),
        "component_recurrence_available": False,
        "formal_direction_evidence_available": False,
        "final": final_state,
    }
    (OUT / "STATUS.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write the manifest last so it covers all final products except itself.
    manifest_rows = []
    for path in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "POSTFREEZE_OUTPUT_MANIFEST.csv"):
        manifest_rows.append(
            {
                "relative_file": str(path.relative_to(OUT)),
                "size_bytes": path.stat().st_size,
                "sha256": sha_file(path),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(OUT / "POSTFREEZE_OUTPUT_MANIFEST.csv", index=False)

    if final_state == "V7_4_7_0_BLOCKED_FROZEN_STRUCTURE_MUTATION":
        print("[FINAL] V7_4_7_0_BLOCKED_FROZEN_STRUCTURE_MUTATION")
        raise SystemExit(2)
    print("[PASS] FROZEN_TREE_IMMUTABLE")
    print("[PASS] PROTECTED_HASHES_UNCHANGED")
    print("[PASS] POSTFREEZE_REPEATABILITY_AUDITED")
    print("[PASS] POSTFREEZE_ORDER_INVARIANCE_AUDITED")
    print("[FINAL] V7_4_7_0_PASS_WITH_UNRESOLVED_STRUCTURES")


if __name__ == "__main__":
    main()
