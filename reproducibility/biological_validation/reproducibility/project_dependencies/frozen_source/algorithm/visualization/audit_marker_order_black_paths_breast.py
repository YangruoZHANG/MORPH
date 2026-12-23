#!/usr/bin/env python3
"""Audit marker-program order on the selected frozen paths before stage labels."""

import networkx as nx
import numpy as np
import pandas as pd

import preview_angular_all_roots_dualspace_breast as base
import preview_stream_paga_biology_breast as bio


def main():
    paths, _, all_pt = base.load_formal_paths()
    cache = np.load(bio.EXPR, allow_pickle=True)
    expression = cache["expression"]
    counts = cache["counts"]
    gene_index = {g: i for i, g in enumerate(cache["genes"].astype(str))}
    rows = []
    for root, path in paths.items():
        pt = all_pt[all_pt.root.eq(root)].set_index("node_id")
        calls = bio.call_programs(root, pt.index, expression, gene_index).set_index("node_id")
        for route_id, terminal in enumerate(path["terminals"], 1):
            route = nx.shortest_path(path["graph"], path["hub"], terminal)
            for stage, ids in [
                ("start", route[:max(1, len(route)//3)]),
                ("middle", route[max(1, len(route)//3):max(2, 2*len(route)//3)]),
                ("end", route[max(2, 2*len(route)//3):]),
            ]:
                if not ids:
                    continue
                weights = np.bincount(calls.loc[ids, "program_class"].to_numpy(int),
                                      weights=counts[ids], minlength=4)
                rows.append(dict(root=root, route=route_id, stage=stage,
                                 n_nodes=len(ids), n_cells=int(weights.sum()),
                                 **{f"fraction_{k}":float(weights[k]/weights.sum())
                                    for k in range(4)},
                                 median_pt=float(pt.loc[ids, "pt_display"].median())))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda x:f"{x:.3f}"))


if __name__ == "__main__":
    main()
