# Table 6 trajectory benchmark scoring package

This package archives the frozen predictions and scoring inputs used for the manuscript's nine-method trajectory comparison. It reproduces the scoring from frozen outputs; it does not refit the nine methods.

## Contents

- 25 positive datasets across five scenario families: bifurcation, trifurcation, deep tree, low counts, and multi-origin (five replicates each). Multi-origin cases have three root partitions, averaged within dataset.
- Five spatial-null negative controls, reported separately from the positive accuracy means.
- Native predictions and status records for MORPH (`NF_v70`), stLearn, Palantir, scFates, Slingshot, Monocle3, PAGA+DPT, CellRank+DPT, and TSCAN.
- Truth tables and log-expression inputs needed by the scorer. Large H5AD and raw-count files are omitted because frozen-output scoring does not read them.

`benchmark_data/partitions.csv` lists 40 root partitions across 30 datasets. `frozen_predictions/<partition>/<method>/` stores native method outputs. `docs/INPUT_SHA256.json` covers all shipped benchmark inputs, predictions, and status records.

## Score the frozen predictions

Requires Python 3.10 or later. From this directory:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python scripts/verify_inputs.py
python run.py
```

The scorer writes to `results/recomputed_local/results/`, leaving the archived manuscript outputs under `results/` unchanged. `results/manuscript_table.csv` is the archived Table 6 table. The scoring audit includes per-root and per-dataset scores, denominators, and a separate spatial-null summary.

## Metric notes

- Positive means weight each of the 25 datasets equally. For multi-origin datasets, the three supplied-root scores are averaged within dataset first.
- Spatial-null cases are excluded from the positive trajectory-accuracy summary and summarized separately.
- Structural metrics can have fewer than 25 valid datasets; the summaries report valid and planned counts.
- Palantir and CellRank+DPT have no unique native tree. Their declared fate-star surrogate is used only for Topo 1-HIM and is not native-tree accuracy.
- Feature importance is calculated by the scorer from expression inputs and frozen predictions.
- Metric definitions and fallback rules are in `docs/METRICS.md`.

## Reproducibility status

The archived manuscript outputs are preserved in `results/`. A complete local rerun of all 360 method/root fits was performed during preparation. Coverage, PT, Cordist and Branch F1 matched the manuscript values to four decimals. Topo 1-HIM and Feature-imp did not match in the available scoring environment. The exact environment used for the archived scoring outputs was not recorded, so this package does not claim exact regeneration of those two columns yet. The method-level comparison is recorded in `docs/REPRODUCIBILITY_NOTE.md`.

The frozen prediction source was the v6 simulation benchmark. Full method reruns require separate native Python and R environments and the omitted raw/H5AD inputs; this package is scoped to transparent scoring of the archived predictions.
