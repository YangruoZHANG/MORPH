from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = ROOT / "benchmark_methods_pack.zip"
OUT = ROOT / "outputs" / "unified_tree_internal_refinement" / "external_benchmark_pack_audit"


DIM_COLS = ["D1_score", "D2_score", "D3_score", "D4_score", "D5_score", "overall_score"]
SUBMETRIC_COLS = [
    "D1.1_CellTypeGradient",
    "D1.2_LocalOrdering",
    "D1.3_GeneMonotonicity",
    "D2.1_SpatialContinuity",
    "D2.2_MoransI",
    "D2.3_BoundaryAdherence",
    "D3.1_BranchPurity",
    "D3.2_BranchSeparation",
    "D3.3_BranchBalance",
    "D4.1_StemnessScore",
    "D4.2_CellTypePlausibility",
    "D4.3_SpatialDistribution",
    "D5.1_RuntimeEfficiency",
    "D5.2_MemoryEfficiency",
    "D5.3_Scalability",
]


def read_csv_from_zip(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with z.open(name) as fh:
        return pd.read_csv(fh)


def collect_unique_tables(z: zipfile.ZipFile, suffix: str) -> pd.DataFrame:
    frames = []
    for name in z.namelist():
        if name.endswith(suffix):
            df = read_csv_from_zip(z, name)
            df["source_entry"] = name
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    comparable_cols = [c for c in merged.columns if c != "source_entry"]
    return merged.drop_duplicates(subset=comparable_cols).reset_index(drop=True)


def first_markdown(z: zipfile.ZipFile, suffix: str) -> str:
    for name in z.namelist():
        if name.endswith(suffix):
            return z.read(name).decode("utf-8", errors="replace")
    return ""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = z.namelist()
        method_dirs = sorted(
            {
                n.split("/")[1]
                for n in names
                if n.startswith("benchmark_methods_pack/")
                and len(n.split("/")) > 2
                and n.split("/")[1] not in {"comparison", ""}
            }
        )

        dim = collect_unique_tables(z, "dimension_scores.csv")
        sub = collect_unique_tables(z, "submetric_scores.csv")
        evals = collect_unique_tables(z, "evaluation_results.csv")
        summary = collect_unique_tables(z, "benchmark_summary.csv")

        # The package stores lung/breast in dimension_scores.csv and melanoma in
        # melanoma_dimension_scores.csv. The collection function above captures both.
        dim = dim[[c for c in ["method", "dataset", *DIM_COLS, "source_entry"] if c in dim.columns]]
        sub = sub[[c for c in ["method", "dataset", *SUBMETRIC_COLS, "source_entry"] if c in sub.columns]]
        eval_keep = [
            "method",
            "method_key",
            "dataset",
            "n_cells",
            "n_branches",
            "n_roots",
            "runtime_sec",
            "memory_mb",
            *SUBMETRIC_COLS,
            *DIM_COLS,
            "source_entry",
        ]
        evals = evals[[c for c in eval_keep if c in evals.columns]]

        for df in [dim, sub, evals, summary]:
            for col in DIM_COLS + SUBMETRIC_COLS + ["runtime_sec", "memory_mb", "n_cells", "n_branches", "n_roots"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

        dim_unique = dim.drop_duplicates(subset=["method", "dataset", *DIM_COLS]).reset_index(drop=True)
        eval_unique = evals.drop_duplicates(subset=["method", "dataset"]).reset_index(drop=True)
        sub_unique = sub.drop_duplicates(subset=["method", "dataset"]).reset_index(drop=True)

        method_mean = (
            dim_unique.groupby("method")[DIM_COLS]
            .mean()
            .sort_values("overall_score", ascending=False)
            .reset_index()
        )
        method_mean.insert(0, "rank_by_external_overall", range(1, len(method_mean) + 1))

        dataset_rank = dim_unique.copy()
        dataset_rank["rank_within_dataset"] = dataset_rank.groupby("dataset")["overall_score"].rank(
            method="min", ascending=False
        )
        dataset_rank = dataset_rank.sort_values(["dataset", "rank_within_dataset", "method"]).reset_index(drop=True)

        runtime = (
            eval_unique.groupby("method")
            .agg(
                mean_runtime_sec=("runtime_sec", "mean"),
                mean_memory_mb=("memory_mb", "mean"),
                mean_n_branches=("n_branches", "mean"),
                mean_n_roots=("n_roots", "mean"),
                datasets=("dataset", "nunique"),
            )
            .reset_index()
            .sort_values("mean_runtime_sec")
        )

        dim_unique.to_csv(OUT / "external_dimension_scores_unique.csv", index=False, encoding="utf-8")
        sub_unique.to_csv(OUT / "external_submetric_scores_unique.csv", index=False, encoding="utf-8")
        eval_unique.to_csv(OUT / "external_evaluation_results_unique.csv", index=False, encoding="utf-8")
        method_mean.to_csv(OUT / "external_method_dimension_means.csv", index=False, encoding="utf-8")
        dataset_rank.to_csv(OUT / "external_dataset_rankings.csv", index=False, encoding="utf-8")
        runtime.to_csv(OUT / "external_runtime_memory_summary.csv", index=False, encoding="utf-8")

        framework_text = first_markdown(z, "unified_evaluation_report.md")
        has_aigc = any("AIGC:" in z.read(n).decode("utf-8", errors="replace")[:500] for n in names if n.endswith("/report.md"))

    lines = [
        "# Benchmark Methods Pack Audit",
        "",
        "## What Is Inside",
        "",
        f"- Source zip: `{ZIP_PATH.name}`",
        f"- Method folders: {', '.join(method_dirs)}",
        "- Public/standard method results present: PAGA+DPT, Palantir, CellRank, stLearn, AMCP.",
        "- Result tables include dimension-level scores, submetric-level scores, runtime/memory, reports, adapted code, original code snapshots, and method-specific visualization PNGs.",
        "",
        "## External Dimension Mean Ranking",
        "",
        method_mean.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Dataset-Level Ranking",
        "",
        dataset_rank[["dataset", "rank_within_dataset", "method", *DIM_COLS]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Can This Be Added To Our Results?",
        "",
        "Yes, but only as an external/public-method benchmark supplement, not as part of the main unified simulation leaderboard.",
        "",
        "Recommended uses:",
        "",
        "1. Add a supplementary table comparing PAGA+DPT, Palantir, CellRank, stLearn, and AMCP on lung/breast/melanoma using the pack's 5-dimensional framework.",
        "2. Add a small external-method radar/heatmap panel using D1-D5 plus external overall score.",
        "3. Cite it as an adapted real-data benchmark or external sanity check, clearly separated from our NicheForest unified_eval_kit forest metrics.",
        "4. Use adapted/original code folders as reproducibility support showing which public methods were wrapped.",
        "",
        "Do not do this:",
        "",
        "1. Do not mix `D1_score`-`D5_score` or `overall_score` with our `forest_root_F1`, `forest_pt_SR`, or NicheForest composite in a single ranking.",
        "2. Do not claim the pack's external `overall_score` is the same metric as our current `composite`.",
        "3. Do not use the method reports as primary literature citations without checking the original papers.",
        "",
        "## Caution Notes",
        "",
        "- The external framework is 5-dimensional: D1 pseudotime quality, D2 spatial consistency, D3 branch structure, D4 root plausibility, D5 computational efficiency.",
        "- The main NicheForest benchmark currently uses ground-truth forest metrics on simulated multi-origin datasets; this pack uses lung/breast/melanoma real-data-style metrics.",
        "- The pack's `benchmark_summary.csv` contains very small `overall_score` values because it uses a different coarse summary; the more useful table is `dimension_scores.csv` / `melanoma_dimension_scores.csv`.",
        f"- Method report files contain AIGC metadata: {'yes' if has_aigc else 'no'}. Treat prose in reports as draft documentation, not authoritative citation text.",
        "",
        "## Output Tables",
        "",
        "- `external_dimension_scores_unique.csv`: unique D1-D5 rows across lung/breast/melanoma.",
        "- `external_submetric_scores_unique.csv`: unique 15-submetric rows.",
        "- `external_evaluation_results_unique.csv`: full unique evaluation rows including runtime/memory.",
        "- `external_method_dimension_means.csv`: method-level external benchmark means.",
        "- `external_dataset_rankings.csv`: per-dataset external ranking.",
        "- `external_runtime_memory_summary.csv`: runtime/memory summary.",
        "",
    ]
    if framework_text:
        lines.extend(
            [
                "## Framework Text Snapshot",
                "",
                "The included report states that the external framework uses weights D1=0.25, D2=0.25, D3=0.20, D4=0.20, D5=0.10.",
                "",
            ]
        )
    (OUT / "BENCHMARK_METHODS_PACK_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote audit outputs to {OUT}")


if __name__ == "__main__":
    main()
