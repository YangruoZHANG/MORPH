#!/usr/bin/env python3
"""Condition-stratified validation of frozen v7.4.7 trajectory interpretations.

This script is deliberately post-freeze.  It reads formal node pseudotime and
cell-to-metacell assignments, but never changes roots, nodes, edges, direction,
membership, components, or any frozen threshold.

The statistical unit is a metacell-by-sample aggregate.  Programme scores are
computed from dataset-wide z-scored log expression.  The analysis reports:

* unadjusted and covariate-adjusted pseudotime coefficients;
* cluster-robust standard errors by biological sample;
* within-condition coefficients;
* leave-one-condition and leave-one-sample-out sign stability;
* a fixed-seed permutation test that shuffles pseudotime within the primary
  condition while retaining the formal trajectory cells and covariates.

The classifications are descriptive interpretation audits, not method gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse
from statsmodels.stats.multitest import multipletests


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dense_selected_expression(adata, indices: list[int], source: str) -> np.ndarray:
    matrix = adata[:, indices].layers[source] if source != "X" else adata[:, indices].X
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float64)
    if source == "X":
        totals = matrix.sum(axis=1)
        matrix = np.log1p(matrix * (10000.0 / np.maximum(totals, 1.0))[:, None])
    return matrix


def weighted_design(frame: pd.DataFrame, covariates: list[str]) -> tuple[np.ndarray, list[str]]:
    pieces = [pd.Series(1.0, index=frame.index, name="intercept"), frame["pt_scaled"].astype(float)]
    names = ["intercept", "pt_scaled"]
    for column in covariates:
        values = frame[column].fillna("missing").astype(str)
        dummies = pd.get_dummies(values, prefix=column, drop_first=True, dtype=float)
        for name in dummies.columns:
            pieces.append(dummies[name])
            names.append(str(name))
    design = pd.concat(pieces, axis=1).astype(float)
    # Drop constant or exactly duplicate nuisance columns, retaining intercept/pt.
    keep = [True, True]
    seen: set[bytes] = set()
    for j in range(2, design.shape[1]):
        col = design.iloc[:, j].to_numpy(float)
        key = col.tobytes()
        valid = np.nanstd(col) > 1e-12 and key not in seen
        keep.append(valid)
        if valid:
            seen.add(key)
    design = design.iloc[:, keep]
    names = [name for name, flag in zip(names, keep) if flag]
    return design.to_numpy(float), names


def fit_wls(
    frame: pd.DataFrame,
    score_column: str,
    covariates: list[str],
    sample_column: str,
) -> dict[str, Any]:
    work = frame.dropna(subset=[score_column, "pt_scaled"]).copy()
    if len(work) < 4 or work["pt_scaled"].nunique() < 3:
        return {
            "n_rows": len(work),
            "n_cells": int(work.get("n_cells", pd.Series(dtype=float)).sum()),
            "coefficient": np.nan,
            "standard_error": np.nan,
            "p_value": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "r_squared": np.nan,
            "n_sample_clusters": 0,
            "design_rank": 0,
            "design_columns": "",
        }
    design, names = weighted_design(work, covariates)
    outcome = work[score_column].to_numpy(float)
    weights = np.maximum(work["n_cells"].to_numpy(float), 1.0)
    model = sm.WLS(outcome, design, weights=weights)
    sample_groups = work[sample_column].fillna("missing").astype(str)
    n_clusters = int(sample_groups.nunique())
    if n_clusters >= 3:
        fitted = model.fit(cov_type="cluster", cov_kwds={"groups": sample_groups.to_numpy()})
    else:
        fitted = model.fit(cov_type="HC3")
    index = names.index("pt_scaled")
    ci = np.asarray(fitted.conf_int())[index]
    return {
        "n_rows": int(len(work)),
        "n_cells": int(work["n_cells"].sum()),
        "coefficient": float(fitted.params[index]),
        "standard_error": float(fitted.bse[index]),
        "p_value": float(fitted.pvalues[index]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "r_squared": float(getattr(fitted, "rsquared", np.nan)),
        "n_sample_clusters": n_clusters,
        "design_rank": int(np.linalg.matrix_rank(design)),
        "design_columns": "|".join(names),
    }


def sign_fraction(values: list[float], reference: float) -> float:
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not len(finite) or not np.isfinite(reference) or abs(reference) <= 1e-12:
        return np.nan
    return float(np.mean(np.sign(finite) == np.sign(reference)))


def permutation_test(
    frame: pd.DataFrame,
    score_column: str,
    covariates: list[str],
    sample_column: str,
    primary_stratum: str,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    observed = fit_wls(frame, score_column, covariates, sample_column)["coefficient"]
    null = []
    base = frame.copy()
    grouped_indices = [
        group.index.to_numpy()
        for _, group in base.groupby(primary_stratum, dropna=False, observed=False)
        if len(group) > 1
    ]
    original_pt = base["pt_scaled"].copy()
    for permutation_id in range(n_permutations):
        permuted = original_pt.copy()
        for indices in grouped_indices:
            permuted.loc[indices] = rng.permutation(original_pt.loc[indices].to_numpy())
        base["pt_scaled"] = permuted
        coefficient = fit_wls(base, score_column, covariates, sample_column)["coefficient"]
        null.append(coefficient)
    base["pt_scaled"] = original_pt
    finite = np.asarray([v for v in null if np.isfinite(v)], dtype=float)
    empirical_p = (
        float((1 + np.sum(np.abs(finite) >= abs(observed))) / (1 + len(finite)))
        if np.isfinite(observed) and len(finite)
        else np.nan
    )
    summary = {
        "observed_coefficient": observed,
        "n_valid_permutations": int(len(finite)),
        "empirical_two_sided_p": empirical_p,
        "null_mean": float(np.mean(finite)) if len(finite) else np.nan,
        "null_sd": float(np.std(finite)) if len(finite) else np.nan,
        "null_q025": float(np.quantile(finite, 0.025)) if len(finite) else np.nan,
        "null_q975": float(np.quantile(finite, 0.975)) if len(finite) else np.nan,
    }
    rows = [
        {"permutation_id": i, "coefficient": value}
        for i, value in enumerate(null)
    ]
    return summary, rows


def classify(
    unadjusted: dict[str, Any],
    adjusted: dict[str, Any],
    permutation: dict[str, Any],
    within_values: list[float],
    loo_group_values: list[float],
    config: dict[str, Any],
) -> tuple[str, dict[str, float]]:
    thresholds = config["classification"]
    reference = adjusted["coefficient"]
    within_sign = sign_fraction(within_values, reference)
    loo_sign = sign_fraction(loo_group_values, reference)
    metrics = {
        "within_stratum_sign_fraction": within_sign,
        "leave_one_group_sign_fraction": loo_sign,
    }
    if not np.isfinite(reference):
        return "insufficient_stratum_overlap", metrics
    same_as_unadjusted = (
        np.isfinite(unadjusted["coefficient"])
        and np.sign(unadjusted["coefficient"]) == np.sign(reference)
    )
    empirical_p = permutation["empirical_two_sided_p"]
    enough_within = len([x for x in within_values if np.isfinite(x)]) >= thresholds["minimum_valid_within_strata"]
    if not np.isfinite(empirical_p) or not enough_within:
        return "insufficient_stratum_overlap", metrics
    if empirical_p >= thresholds["permutation_alpha"] or not same_as_unadjusted:
        return "not_supported_after_condition_adjustment", metrics
    if (
        np.isfinite(within_sign)
        and within_sign >= thresholds["minimum_within_stratum_sign_fraction"]
        and np.isfinite(loo_sign)
        and loo_sign >= thresholds["minimum_leave_one_group_sign_fraction"]
    ):
        return "robust_after_condition_adjustment", metrics
    return "condition_sensitive_but_residual_trend", metrics


def plot_target(
    output: Path,
    target_label: str,
    within: pd.DataFrame,
    unadjusted: dict[str, Any],
    adjusted: dict[str, Any],
) -> None:
    rows = [
        ("unadjusted", unadjusted["coefficient"], unadjusted["ci_low"], unadjusted["ci_high"]),
        ("covariate-adjusted", adjusted["coefficient"], adjusted["ci_low"], adjusted["ci_high"]),
    ]
    for row in within.itertuples(index=False):
        rows.append((f"within {row.stratum_value}", row.coefficient, row.ci_low, row.ci_high))
    frame = pd.DataFrame(rows, columns=["label", "coefficient", "ci_low", "ci_high"])
    frame = frame[np.isfinite(frame["coefficient"])].copy()
    if frame.empty:
        return
    y = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(8.5, max(3.2, 0.42 * len(frame) + 1.4)))
    xerr = np.vstack(
        [
            frame["coefficient"].to_numpy() - frame["ci_low"].to_numpy(),
            frame["ci_high"].to_numpy() - frame["coefficient"].to_numpy(),
        ]
    )
    ax.errorbar(frame["coefficient"], y, xerr=xerr, fmt="o", color="#225ea8", ecolor="#9ecae1", capsize=3)
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_yticks(y, frame["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Programme-score change across scaled formal pseudotime")
    ax.set_title(target_label)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("algorithm/interpretation/condition_stratified_trajectory_validation_v747.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports/all7_biological_report/condition_stratified_validation_v747"),
    )
    args = parser.parse_args()

    project = args.project_root.resolve()
    config_path = (project / args.config).resolve()
    output = (project / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_hash = sha256(config_path)
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    direction_root = project / "outputs/v7_4_7_0_all7_relation_aware_FINAL/direction"
    geneset_path = bundle / "config/BIOLOGICAL_PROCESS_GENE_SETS.csv"
    genesets = pd.read_csv(geneset_path)

    lock = {
        "method_id": config["method_id"],
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "config_locked_before_results": True,
        "formal_inputs_read_only": True,
        "tree_mutated": False,
        "direction_mutated": False,
        "thresholds_mutated": False,
        "input_hashes": {"gene_sets": sha256(geneset_path)},
    }
    (output / "CONFIG_LOCK.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"[CONFIG_LOCK] {config_hash}", flush=True)

    targets_by_dataset: dict[str, list[dict[str, Any]]] = {}
    for target in config["targets"]:
        targets_by_dataset.setdefault(target["dataset"], []).append(target)

    target_rows: list[dict[str, Any]] = []
    all_program_rows: list[dict[str, Any]] = []
    within_rows: list[dict[str, Any]] = []
    loo_rows: list[dict[str, Any]] = []
    permutation_rows: list[dict[str, Any]] = []
    gene_rows: list[dict[str, Any]] = []
    audit_inputs: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(config["seed"]))

    for dataset, targets in targets_by_dataset.items():
        print(f"[DATASET] {dataset}", flush=True)
        h5ad_path = bundle / f"data/raw_h5ad/{dataset}.h5ad"
        mapping_path = bundle / f"data/{dataset}/cell_to_metacell.csv"
        direction_path = direction_root / dataset / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv"
        lock["input_hashes"][f"{dataset}_h5ad"] = sha256(h5ad_path)
        lock["input_hashes"][f"{dataset}_mapping"] = sha256(mapping_path)
        lock["input_hashes"][f"{dataset}_direction_nodes"] = sha256(direction_path)
        mapping = pd.read_csv(mapping_path).sort_values("cell_index").reset_index(drop=True)
        direction = pd.read_csv(direction_path)
        adata = ad.read_h5ad(h5ad_path, backed="r")
        if len(mapping) != adata.n_obs:
            raise RuntimeError(f"{dataset}: mapping row count differs from h5ad")
        if not np.array_equal(mapping["cell_index"].to_numpy(int), np.arange(adata.n_obs)):
            raise RuntimeError(f"{dataset}: cell-index universe is not exact")
        if "cell_name" in mapping and not np.array_equal(
            mapping["cell_name"].astype(str).to_numpy(), adata.obs_names.astype(str).to_numpy()
        ):
            raise RuntimeError(f"{dataset}: cell names do not align after cell-index sort")

        dataset_programs = genesets.groupby("process_label", sort=False)["gene"].apply(list).to_dict()
        upper = {str(g).upper(): i for i, g in enumerate(adata.var_names)}
        needed_symbols = sorted(
            {str(g).upper() for values in dataset_programs.values() for g in values if str(g).upper() in upper}
        )
        selected_indices = [upper[g] for g in needed_symbols]
        source = "log_normalized" if "log_normalized" in adata.layers else "X"
        expression = dense_selected_expression(adata, selected_indices, source)
        mean = expression.mean(axis=0)
        sd = expression.std(axis=0)
        sd[sd <= 1e-8] = 1.0
        z = (expression - mean) / sd
        symbol_to_local = {symbol: i for i, symbol in enumerate(needed_symbols)}
        programme_scores: dict[str, np.ndarray] = {}
        programme_available: dict[str, list[str]] = {}
        for label, symbols in dataset_programs.items():
            available = [str(g).upper() for g in symbols if str(g).upper() in symbol_to_local]
            programme_available[label] = available
            if available:
                idx = [symbol_to_local[g] for g in available]
                programme_scores[label] = z[:, idx].mean(axis=1)
            else:
                programme_scores[label] = np.full(adata.n_obs, np.nan)

        metadata = adata.obs.reset_index(drop=True).copy()
        audit_inputs.append(
            {
                "dataset": dataset,
                "n_cells": int(adata.n_obs),
                "n_genes": int(adata.n_vars),
                "expression_source": source,
                "available_program_genes": len(needed_symbols),
            }
        )

        for target in targets:
            root = str(target["root_cluster"])
            component_id = int(target["component_id"])
            claimed = target["claimed_program"]
            covariates = list(target["adjustment_covariates"])
            primary = str(target["primary_stratum"])
            sample_column = str(target["sample_column"])
            missing = [c for c in covariates + [primary, sample_column] if c not in metadata.columns]
            if missing:
                raise RuntimeError(f"{dataset}/{root}/{component_id}: missing metadata columns {missing}")
            nodes = direction[
                direction["root_cluster"].astype(str).eq(root)
                & pd.to_numeric(direction["component_id"], errors="coerce").eq(component_id)
            ].copy()
            if nodes.empty:
                raise RuntimeError(f"{dataset}/{root}/{component_id}: formal component nodes missing")
            node_pt = nodes.set_index(nodes["node_name"].astype(str))["constrained_pseudotime"].to_dict()
            cell_pt = mapping["metacell_id"].astype(str).map(node_pt)
            selected = cell_pt.notna().to_numpy()
            cell_frame = pd.DataFrame(
                {
                    "metacell_id": mapping.loc[selected, "metacell_id"].astype(str).to_numpy(),
                    "pseudotime": cell_pt.loc[selected].to_numpy(float),
                }
            )
            for column in sorted(set(covariates + [primary, sample_column])):
                values = metadata.loc[selected, column].astype(object)
                cell_frame[column] = values.where(pd.notna(values), "missing").astype(str).to_numpy()
            for label, scores in programme_scores.items():
                cell_frame[f"score__{label}"] = scores[selected]

            group_columns: list[str] = []
            for column in ["metacell_id", sample_column] + covariates + [primary]:
                if column not in group_columns:
                    group_columns.append(column)
            aggregation = {"pseudotime": "first"}
            for label in programme_scores:
                aggregation[f"score__{label}"] = "mean"
            aggregates = (
                cell_frame.groupby(group_columns, dropna=False, observed=False)
                .agg(**{"n_cells": ("pseudotime", "size")}, **{k: (k, v) for k, v in aggregation.items()})
                .reset_index()
            )
            aggregates = aggregates[
                aggregates["n_cells"] >= int(config["minimum_cells_per_aggregate"])
            ].reset_index(drop=True)
            pt_min, pt_max = aggregates["pseudotime"].min(), aggregates["pseudotime"].max()
            aggregates["pt_scaled"] = (
                (aggregates["pseudotime"] - pt_min) / (pt_max - pt_min)
                if pt_max > pt_min
                else 0.0
            )

            target_key = f"{dataset}__{root}__component_{component_id}"
            programme_result_cache: dict[str, dict[str, Any]] = {}
            for label in programme_scores:
                score_column = f"score__{label}"
                unadjusted = fit_wls(aggregates, score_column, [], sample_column)
                adjusted = fit_wls(aggregates, score_column, covariates, sample_column)
                row = {
                    "target_key": target_key,
                    "dataset": dataset,
                    "root_cluster": root,
                    "component_id": component_id,
                    "program": label,
                    "is_claimed_program": bool(label == claimed),
                    "available_genes": len(programme_available[label]),
                    "available_gene_symbols": "|".join(programme_available[label]),
                    **{f"unadjusted_{k}": v for k, v in unadjusted.items()},
                    **{f"adjusted_{k}": v for k, v in adjusted.items()},
                }
                all_program_rows.append(row)
                programme_result_cache[label] = {"unadjusted": unadjusted, "adjusted": adjusted}

            if claimed is None:
                target_rows.append(
                    {
                        "target_key": target_key,
                        "dataset": dataset,
                        "root_cluster": root,
                        "component_id": component_id,
                        "claimed_program": "",
                        "classification": "unresolved_negative_control_no_new_label",
                        "n_component_cells": int(selected.sum()),
                        "n_aggregates": int(len(aggregates)),
                        "config_sha256": config_hash,
                    }
                )
                continue
            if claimed not in programme_scores:
                raise RuntimeError(f"{target_key}: claimed programme missing from gene-set config")

            score_column = f"score__{claimed}"
            unadjusted = programme_result_cache[claimed]["unadjusted"]
            adjusted = programme_result_cache[claimed]["adjusted"]
            current_within = []
            for stratum, sub in aggregates.groupby(primary, dropna=False, observed=False):
                if (
                    len(sub) < int(config["minimum_rows_per_stratum"])
                    or sub["pt_scaled"].nunique() < int(config["minimum_unique_pseudotime_per_stratum"])
                ):
                    result = fit_wls(sub.iloc[0:0], score_column, [], sample_column)
                    eligible = False
                else:
                    result = fit_wls(sub, score_column, [], sample_column)
                    eligible = True
                    current_within.append(result["coefficient"])
                within_rows.append(
                    {
                        "target_key": target_key,
                        "stratum_column": primary,
                        "stratum_value": str(stratum),
                        "eligible": eligible,
                        **result,
                    }
                )

            current_loo_group = []
            for omitted in sorted(aggregates[primary].fillna("missing").astype(str).unique()):
                sub = aggregates[aggregates[primary].fillna("missing").astype(str) != omitted]
                result = fit_wls(sub, score_column, covariates, sample_column)
                current_loo_group.append(result["coefficient"])
                loo_rows.append(
                    {
                        "target_key": target_key,
                        "leave_out_type": "primary_stratum",
                        "leave_out_value": omitted,
                        **result,
                    }
                )
            current_loo_sample = []
            for omitted in sorted(aggregates[sample_column].fillna("missing").astype(str).unique()):
                sub = aggregates[aggregates[sample_column].fillna("missing").astype(str) != omitted]
                result = fit_wls(sub, score_column, covariates, sample_column)
                current_loo_sample.append(result["coefficient"])
                loo_rows.append(
                    {
                        "target_key": target_key,
                        "leave_out_type": "sample",
                        "leave_out_value": omitted,
                        **result,
                    }
                )

            permutation, null_rows = permutation_test(
                aggregates,
                score_column,
                covariates,
                sample_column,
                primary,
                int(config["n_permutations"]),
                rng,
            )
            for row in null_rows:
                row["target_key"] = target_key
            permutation_rows.extend(null_rows)
            classification, stability = classify(
                unadjusted,
                adjusted,
                permutation,
                current_within,
                current_loo_group,
                config,
            )

            # Gene-level adjusted effects for the predeclared claimed programme.
            available = programme_available[claimed]
            gene_p = []
            gene_start = len(gene_rows)
            for symbol in available:
                local = symbol_to_local[symbol]
                cell_frame[f"gene__{symbol}"] = z[selected, local]
                gene_agg = (
                    cell_frame.groupby(group_columns, dropna=False, observed=False)
                    .agg(n_cells=("pseudotime", "size"), pseudotime=("pseudotime", "first"), score=(f"gene__{symbol}", "mean"))
                    .reset_index()
                )
                gene_agg = gene_agg[
                    gene_agg["n_cells"] >= int(config["minimum_cells_per_aggregate"])
                ].reset_index(drop=True)
                gene_agg["pt_scaled"] = (
                    (gene_agg["pseudotime"] - pt_min) / (pt_max - pt_min)
                    if pt_max > pt_min
                    else 0.0
                )
                result = fit_wls(gene_agg, "score", covariates, sample_column)
                gene_p.append(result["p_value"])
                gene_rows.append(
                    {
                        "target_key": target_key,
                        "program": claimed,
                        "gene": symbol,
                        **result,
                    }
                )
            if gene_p:
                valid = np.isfinite(gene_p)
                q_values = np.full(len(gene_p), np.nan)
                if np.any(valid):
                    q_values[valid] = multipletests(np.asarray(gene_p)[valid], method="fdr_bh")[1]
                for row, q in zip(gene_rows[gene_start:], q_values):
                    row["adjusted_p_value_bh"] = q

            sample_sign = sign_fraction(current_loo_sample, adjusted["coefficient"])
            target_rows.append(
                {
                    "target_key": target_key,
                    "dataset": dataset,
                    "root_cluster": root,
                    "component_id": component_id,
                    "claimed_program": claimed,
                    "classification": classification,
                    "n_component_cells": int(selected.sum()),
                    "n_aggregates": int(len(aggregates)),
                    "available_program_genes": len(programme_available[claimed]),
                    "unadjusted_coefficient": unadjusted["coefficient"],
                    "unadjusted_p_value": unadjusted["p_value"],
                    "adjusted_coefficient": adjusted["coefficient"],
                    "adjusted_standard_error": adjusted["standard_error"],
                    "adjusted_p_value_cluster_robust": adjusted["p_value"],
                    "adjusted_ci_low": adjusted["ci_low"],
                    "adjusted_ci_high": adjusted["ci_high"],
                    "permutation_p_value": permutation["empirical_two_sided_p"],
                    "within_stratum_sign_fraction": stability["within_stratum_sign_fraction"],
                    "leave_one_group_sign_fraction": stability["leave_one_group_sign_fraction"],
                    "leave_one_sample_sign_fraction": sample_sign,
                    "n_valid_within_strata": len([x for x in current_within if np.isfinite(x)]),
                    "n_primary_strata": int(aggregates[primary].nunique()),
                    "n_samples": int(aggregates[sample_column].nunique()),
                    "config_sha256": config_hash,
                }
            )
            within_frame = pd.DataFrame([r for r in within_rows if r["target_key"] == target_key])
            plot_target(
                output / f"{target_key}_condition_stratified_forest.png",
                f"{dataset} {root} component {component_id}: {claimed}",
                within_frame,
                unadjusted,
                adjusted,
            )
            print(f"[TARGET] {target_key} {classification}", flush=True)
        adata.file.close()

    (output / "CONFIG_LOCK.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    target_frame = pd.DataFrame(target_rows)
    target_frame.to_csv(output / "TARGET_PROGRAM_VALIDATION.csv", index=False, encoding="utf-8-sig")
    all_program_frame = pd.DataFrame(all_program_rows)
    all_program_frame["adjusted_program_fdr_bh"] = np.nan
    for _, indices in all_program_frame.groupby("target_key").groups.items():
        p_values = pd.to_numeric(
            all_program_frame.loc[indices, "adjusted_p_value"], errors="coerce"
        ).to_numpy(float)
        valid = np.isfinite(p_values)
        q_values = np.full(len(p_values), np.nan)
        if np.any(valid):
            q_values[valid] = multipletests(p_values[valid], method="fdr_bh")[1]
        all_program_frame.loc[indices, "adjusted_program_fdr_bh"] = q_values
    all_program_frame.to_csv(
        output / "ALL_PROGRAM_ADJUSTED_RESULTS.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(within_rows).to_csv(
        output / "WITHIN_CONDITION_RESULTS.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(loo_rows).to_csv(
        output / "LEAVE_ONE_GROUP_OUT_RESULTS.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(permutation_rows).to_csv(
        output / "PERMUTATION_NULL_COEFFICIENTS.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(gene_rows).to_csv(
        output / "CLAIMED_PROGRAM_GENE_LEVEL_RESULTS.csv", index=False, encoding="utf-8-sig"
    )
    audit = {
        "method_id": config["method_id"],
        "config_sha256": config_hash,
        "formal_inputs_read_only": True,
        "tree_mutated": False,
        "direction_mutated": False,
        "thresholds_mutated": False,
        "classification_is_descriptive": True,
        "datasets": audit_inputs,
        "n_targets": int(len(target_frame)),
        "n_claimed_targets": int(target_frame["claimed_program"].astype(str).ne("").sum()),
        "outputs": sorted(p.name for p in output.iterdir() if p.is_file()),
    }
    (output / "RUN_AUDIT.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# v7.4.7 condition-stratified trajectory interpretation validation",
        "",
        f"- Locked config SHA-256: `{config_hash}`",
        "- Frozen topology, direction, membership, roots, and thresholds were not changed.",
        "- Statistical unit: metacell-by-sample aggregate.",
        "- Classifications are interpretation audits, not tree gates.",
        "",
        "## Target results",
        "",
        "| Dataset/root/component | Predeclared programme | Classification | Adjusted coefficient | Permutation P | Within-condition sign | Leave-condition-out sign | Leave-sample-out sign |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in target_rows:
        if not row.get("claimed_program"):
            lines.append(
                f"| {row['dataset']}/{row['root_cluster']}/{row['component_id']} | unresolved control | "
                f"{row['classification']} | NA | NA | NA | NA | NA |"
            )
            continue
        lines.append(
            f"| {row['dataset']}/{row['root_cluster']}/{row['component_id']} | {row['claimed_program']} | "
            f"{row['classification']} | {row['adjusted_coefficient']:.4f} | {row['permutation_p_value']:.4g} | "
            f"{row['within_stratum_sign_fraction']:.3f} | {row['leave_one_group_sign_fraction']:.3f} | "
            f"{row['leave_one_sample_sign_fraction']:.3f} |"
        )
    lines += [
        "",
        "## Interpretation contract",
        "",
        "- A robust result supports a programme gradient that remains after measured-condition adjustment.",
        "- It does not prove experimental time, lineage conversion, or causality.",
        "- A condition-sensitive result keeps the formal trajectory but requires condition-associated wording.",
        "- Unresolved controls are not assigned a new biological label by this audit.",
    ]
    (output / "CONDITION_STRATIFIED_VALIDATION_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("[FINAL] CONDITION_STRATIFIED_VALIDATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
