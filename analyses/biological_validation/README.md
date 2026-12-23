# Biological reference and controlled method analyses

The master result table identifies the original values and their source tables. The sample and dataset audit documents external study design, aliases, overlapping studies, negative results and unavailable observations. These analyses describe cell states and expression-direction matching.

```sh
python -m pip install -r analyses/biological_validation/reproducibility/requirements.txt
python analyses/biological_validation/scripts/portable_numerical_replay.py
```

To refit an individual method condition, copy the repository, move the selected saved job from `controlled_fits/<cohort>/<condition>/` in that copy, and run:

```sh
python analyses/biological_validation/scripts/controlled_fit.py --cohort R1-b0 --condition held14
```

Applicable cohorts are `R0-b0`, `R1-b0`, and `R2-b0`; conditions are `full_features` and `held14`. Exact cached input operators are provided. The extraction-only `--prepare` route requires the original reference-project layout. The shipped model entries use checked input caches and the reference modules under `algorithm/reference/`. CellRank and PAGA can share a DPT order. R2 terminal GPCCA failures remain in the status outputs.
