#!/usr/bin/env python3
"""Generate a preregistered, GSE-independent synthetic edge-gate benchmark.

This generator creates structural truth at simulation time.  The hidden latent
variables are written exclusively to truth/evaluation files; they are not inputs
to a gate.  Candidate-edge evidence is calculated from expression and spatial
coordinates only.  The output is intentionally separate from BASE_CASCAT and
from all historical/GSE results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


VERSION = "v1.1.0"
SCENARIOS = (
    "2root_separated", "3root_convergence", "cyclic_flow",
    "distributed_basin", "overlapping_roots", "shortcut_noise", "mixed_noise",
)
N_CELLS = 320
N_GENES = 96
N_REPEATS = 10
BOOTSTRAP_REPEATS = 24


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _centers(scenario: str) -> np.ndarray:
    lookup = {
        "2root_separated": [[0.16, 0.22], [0.84, 0.76]],
        "3root_convergence": [[0.16, 0.20], [0.84, 0.23], [0.50, 0.86]],
        "cyclic_flow": [[0.20, 0.50], [0.80, 0.50], [0.50, 0.18]],
        "distributed_basin": [[0.16, 0.28], [0.20, 0.68], [0.84, 0.52]],
        "overlapping_roots": [[0.31, 0.43], [0.45, 0.51], [0.81, 0.74]],
        "shortcut_noise": [[0.18, 0.21], [0.82, 0.24], [0.50, 0.84]],
        "mixed_noise": [[0.17, 0.24], [0.83, 0.27], [0.51, 0.82]],
    }
    return np.asarray(lookup[scenario], dtype=float)


def _coords(scenario: str, centers: np.ndarray, basin: np.ndarray, pt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(basin)
    coords = np.zeros((n, 2), dtype=float)
    if scenario == "cyclic_flow":
        # Each root starts on a distinct sector and advances around one shared cycle.
        theta0 = np.asarray([np.pi, 0.0, -np.pi / 2])
        theta = theta0[basin] + 1.55 * np.pi * pt
        radius = 0.28 + rng.normal(0.0, 0.018, n)
        coords[:, 0] = 0.5 + radius * np.cos(theta)
        coords[:, 1] = 0.5 + radius * np.sin(theta)
    else:
        shared_target = np.asarray([0.51, 0.51])
        targets = np.repeat(shared_target[None, :], len(centers), axis=0)
        if scenario == "2root_separated":
            targets = np.asarray([[0.38, 0.36], [0.64, 0.63]])
        elif scenario == "distributed_basin":
            targets = np.asarray([[0.46, 0.30], [0.45, 0.69], [0.59, 0.54]])
        elif scenario == "overlapping_roots":
            targets = np.asarray([[0.59, 0.58], [0.57, 0.56], [0.61, 0.59]])
        coords = (1.0 - pt[:, None]) * centers[basin] + pt[:, None] * targets[basin]
        coords += rng.normal(0.0, 0.032 if scenario != "mixed_noise" else 0.050, coords.shape)
    return np.clip(coords, 0.0, 1.0)


def _expression(basin: np.ndarray, pt: np.ndarray, scenario: str, rng: np.random.Generator) -> np.ndarray:
    n = len(basin)
    x = rng.normal(0.0, 0.42 if scenario != "mixed_noise" else 0.72, (n, N_GENES))
    # Shared trajectory programmes, root-specific programmes, and nuisance genes.
    x[:, 0:6] += (2.2 * pt[:, None])
    x[:, 6:12] += (1.6 * np.sin(np.pi * pt)[:, None])
    for root in np.unique(basin):
        idx = basin == root
        start = 12 + 8 * int(root)
        x[idx, start:start + 8] += 2.6 * (1.0 - pt[idx, None])
    if scenario == "cyclic_flow":
        x[:, 40:48] += 1.3 * np.sin(2 * np.pi * pt)[:, None]
    if scenario in {"shortcut_noise", "mixed_noise"}:
        noisy = rng.choice(n, size=n // (4 if scenario == "shortcut_noise" else 3), replace=False)
        x[noisy, 56:68] += rng.normal(1.8, 0.35, (len(noisy), 12))
    if scenario == "mixed_noise":
        x[:, 72:96] += rng.normal(0.0, 1.1, (n, 24))
    return np.maximum(x, 0.0).astype(np.float32)


def _edge_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _latent_true_edges(scenario: str, basin: np.ndarray, pt: np.ndarray) -> set[tuple[int, int]]:
    """Topology is defined here, before any expression/spatial evidence exists."""
    result: set[tuple[int, int]] = set()
    groups: list[np.ndarray] = []
    for root in sorted(np.unique(basin)):
        groups.append(np.flatnonzero(basin == root))
    if scenario in {"3root_convergence", "cyclic_flow"}:
        # The terminal region is a deliberately specified shared true structure.
        groups.extend([np.flatnonzero(pt >= 0.74)])
    for idx in groups:
        if len(idx) < 2:
            continue
        # A sorted latent-path backbone makes the declared component topology
        # exact: every basin is connected, and the specified terminal group
        # merges basins only for convergence/cycle scenarios.  Extra local
        # neighbours make the truth graph non-chain-like without changing that
        # component contract.
        ordered = idx[np.argsort(pt[idx], kind="stable")]
        for a, b in zip(ordered[:-1], ordered[1:]):
            result.add(_edge_key(int(a), int(b)))
        values = pt[idx, None]
        neigh = cKDTree(values).query(values, k=min(3, len(idx)))[1]
        for local_i, near in enumerate(np.atleast_2d(neigh)):
            for local_j in np.atleast_1d(near)[1:]:
                result.add(_edge_key(int(idx[local_i]), int(idx[int(local_j)])))
    return result


def _spatial_edges(coords: np.ndarray, k: int = 7) -> set[tuple[int, int]]:
    ids = cKDTree(coords).query(coords, k=k + 1)[1]
    out: set[tuple[int, int]] = set()
    for i, near in enumerate(ids):
        for j in np.atleast_1d(near)[1:]:
            out.add(_edge_key(i, int(j)))
    return out


def _explicit_false_edges(scenario: str, basin: np.ndarray, pt: np.ndarray, rng: np.random.Generator) -> set[tuple[int, int]]:
    """False edges are declared by the simulation, never inferred from a gate."""
    out: set[tuple[int, int]] = set()
    if scenario not in {"shortcut_noise", "mixed_noise"}:
        return out
    early = np.flatnonzero(pt < 0.30)
    late = np.flatnonzero(pt > 0.70)
    budget = 32 if scenario == "shortcut_noise" else 56
    attempts = 0
    while len(out) < budget and attempts < budget * 40:
        i = int(rng.choice(early)); j = int(rng.choice(late)); attempts += 1
        if basin[i] != basin[j]:
            out.add(_edge_key(i, j))
    if scenario == "mixed_noise":
        for _ in range(70):
            out.add(_edge_key(int(rng.integers(len(basin))), int(rng.integers(len(basin)))))
    return {edge for edge in out if edge[0] != edge[1]}


def _components(n_nodes: int, edges: set[tuple[int, int]]) -> np.ndarray:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for i, j in edges:
        adjacency[i].append(j); adjacency[j].append(i)
    labels = np.full(n_nodes, -1, dtype=int)
    component = 0
    for start in range(n_nodes):
        if labels[start] >= 0:
            continue
        labels[start] = component; queue: deque[int] = deque([start])
        while queue:
            node = queue.popleft()
            for nxt in adjacency[node]:
                if labels[nxt] < 0:
                    labels[nxt] = component; queue.append(nxt)
        component += 1
    return labels


def _evidence(x: np.ndarray, coords: np.ndarray, edges: set[tuple[int, int]], rng: np.random.Generator) -> pd.DataFrame:
    # All columns below are raw-data-derived inputs.  They are not gate calls.
    z = x.astype(float) - x.mean(axis=0, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    program = x[:, :12].astype(float)
    program = (program - program.mean(axis=0)) / (program.std(axis=0) + 1e-12)
    rows = []
    feature_count = x.shape[1]
    masks = [rng.choice(feature_count, size=max(8, feature_count // 2), replace=False) for _ in range(BOOTSTRAP_REPEATS)]
    for i, j in sorted(edges):
        cosine = float(np.dot(z[i], z[j]))
        distance = float(np.linalg.norm(coords[i] - coords[j]))
        agreement = float(np.exp(-np.mean(np.abs(program[i] - program[j]))))
        recurrence = []
        for mask in masks:
            a = z[i, mask]; b = z[j, mask]
            recurrence.append(float(np.dot(a, b) > 0.20))
        rows.append({
            "source": i, "target": j,
            "similarity_score": cosine,
            "cost_score": distance,
            "conditional_program_agreement": agreement,
            "bootstrap_similarity_recurrence": float(np.mean(recurrence)),
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
        })
    return pd.DataFrame(rows)


def _generate_one(scenario: str, repeat: int, outdir: Path, base_seed: int) -> dict:
    seed = base_seed + 10_000 * SCENARIOS.index(scenario) + repeat
    rng = np.random.default_rng(seed)
    centers = _centers(scenario); n_roots = len(centers)
    basin = rng.integers(0, n_roots, N_CELLS)
    pt = rng.beta(1.25, 1.55, N_CELLS)
    coords = _coords(scenario, centers, basin, pt, rng)
    x = _expression(basin, pt, scenario, rng)
    truth = _latent_true_edges(scenario, basin, pt)
    spatial = _spatial_edges(coords)
    injected = _explicit_false_edges(scenario, basin, pt, rng)
    candidates = truth | spatial | injected
    comp = _components(N_CELLS, truth)
    cell_names = [f"cell_{i:05d}" for i in range(N_CELLS)]

    run = outdir / f"{scenario}_rep{repeat:02d}"
    run.mkdir(parents=True, exist_ok=False)
    adata = ad.AnnData(X=x)
    adata.obs_names = cell_names
    adata.var_names = [f"SYN{i:04d}" for i in range(N_GENES)]
    adata.obsm["spatial"] = coords
    # These are explicitly evaluation-only latent annotations.
    adata.obs["true_basin_evaluation_only"] = pd.Categorical([f"root_{v}" for v in basin])
    adata.obs["true_pseudotime_evaluation_only"] = pt
    adata.obs["true_component_evaluation_only"] = pd.Categorical([f"component_{v}" for v in comp])
    adata.layers["log_normalized"] = np.log1p(x)
    adata.write_h5ad(run / "synthetic.h5ad")

    root_rows = []
    for root in range(n_roots):
        member = np.flatnonzero(basin == root)
        root_cell = int(member[np.argmin(pt[member])])
        root_rows.append({"root_id": f"root_{root}", "root_cell_id": root_cell,
                          "root_cell_name": cell_names[root_cell], "x": centers[root, 0], "y": centers[root, 1],
                          "true_component_id": int(comp[root_cell])})
    pd.DataFrame(root_rows).to_csv(run / "ground_truth_roots.csv", index=False)
    pd.DataFrame({"cell_id": np.arange(N_CELLS), "cell_name": cell_names, "true_basin": basin,
                  "true_component_id": comp, "true_pseudotime_evaluation_only": pt}).to_csv(run / "ground_truth_components.csv", index=False)
    pd.DataFrame(sorted(truth), columns=["source", "target"]).assign(is_true_edge=True).to_csv(run / "ground_truth_edges.csv", index=False)

    edge_truth = pd.DataFrame(sorted(candidates), columns=["source", "target"])
    edge_truth["is_true_edge"] = [edge in truth for edge in zip(edge_truth.source, edge_truth.target)]
    edge_truth["candidate_origin"] = ["true_structure" if e in truth else ("injected_shortcut_or_noise" if e in injected else "spatial_candidate") for e in zip(edge_truth.source, edge_truth.target)]
    edge_truth["same_true_component"] = [bool(comp[i] == comp[j]) for i, j in zip(edge_truth.source, edge_truth.target)]
    edge_truth.to_csv(run / "candidate_edge_truth.csv", index=False)
    evidence = _evidence(x, coords, candidates, rng)
    evidence.to_csv(run / "candidate_edge_evidence_inputs.csv", index=False)

    return {"scenario": scenario, "repeat": repeat, "seed": seed, "n_cells": N_CELLS, "n_roots": n_roots,
            "n_true_edges": len(truth), "n_candidate_edges": len(candidates), "n_false_candidates": len(candidates - truth),
            "n_true_components": int(comp.max() + 1), "run_dir": run.name}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=Path("data") / "synthetic_explicit_edge_gate_benchmark_v1_1")
    ap.add_argument("--base-seed", type=int, default=20260720)
    args = ap.parse_args()
    out = args.output_root.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty benchmark directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "version": VERSION, "scenarios": list(SCENARIOS), "repeats_per_scenario": N_REPEATS,
        "random_seed_rule": "base_seed + 10000 * scenario_index + repeat", "base_seed": args.base_seed,
        "truth_rule": "Edges and components are defined from latent topology before expression and spatial evidence are generated.",
        "gate_input_rule": "true basin, component and pseudotime columns are evaluation-only and must never be supplied to a gate.",
        "evidence_rule": "candidate_edge_evidence_inputs.csv is calculated from expression/spatial data only; it is not a frozen gate.",
        "selection_split": "repeats 00-04 calibration; repeats 05-09 held-out evaluation.",
        "forbidden_inputs": ["GSE", "historical proxy root", "old tree", "old pseudotime", "annotation", "AMCP"],
    }
    (out / "BENCHMARK_PROTOCOL.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows = [_generate_one(s, rep, out, args.base_seed) for s in SCENARIOS for rep in range(N_REPEATS)]
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "BENCHMARK_MANIFEST.csv", index=False)
    checks = []
    for row in manifest.itertuples(index=False):
        run = out / row.run_dir
        gt = pd.read_csv(run / "ground_truth_edges.csv")
        candidate = pd.read_csv(run / "candidate_edge_truth.csv")
        evidence = pd.read_csv(run / "candidate_edge_evidence_inputs.csv")
        gtset = set(zip(gt.source, gt.target)); candset = set(zip(candidate.source, candidate.target))
        checks.append({"scenario": row.scenario, "repeat": row.repeat, "n_true_edges": len(gtset),
                       "n_candidate_edges": len(candset), "truth_subset_candidate": gtset.issubset(candset),
                       "evidence_rows_match_candidates": len(evidence) == len(candidate),
                       "duplicate_candidate_edges": bool(candidate.duplicated(["source", "target"]).any()),
                       "all_true_edges_same_component": bool(candidate.loc[candidate.is_true_edge, "same_true_component"].all())})
    audit = pd.DataFrame(checks)
    audit.to_csv(out / "BENCHMARK_INTEGRITY_AUDIT.csv", index=False)
    if not (audit.truth_subset_candidate.all() and audit.evidence_rows_match_candidates.all()
            and not audit.duplicate_candidate_edges.any() and audit.all_true_edges_same_component.all()):
        raise RuntimeError("synthetic benchmark integrity audit failed")
    hashes = [{"relative_file": str(p.relative_to(out)), "sha256": _sha256(p)} for p in sorted(out.rglob("*")) if p.is_file()]
    pd.DataFrame(hashes).to_csv(out / "BENCHMARK_FILE_HASHES.csv", index=False)
    print(f"[PASS] GENERATED {len(manifest)} synthetic replicates at {out}")
    print("[PASS] TRUE_EDGES_AND_COMPONENTS_DEFINED_AT_SIMULATION_TIME")
    print("[PASS] EVALUATION_ONLY_LATENTS_EXCLUDED_FROM_EVIDENCE")
    print("[FINAL] SYNTHETIC_EXPLICIT_EDGE_GATE_BENCHMARK_READY")


if __name__ == "__main__":
    main()
