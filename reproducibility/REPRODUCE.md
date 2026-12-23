# Reproduction commands

Run from the package root using Python 3.13 unless a module-specific environment record specifies a different release. We recommend a separate environment for each analysis. Clone or copy the extracted tree before running a command that writes reports or results. The complete archive provides the inputs required for steps identified as full-archive steps.

## Verify the distributed files

```text
python verify_package.py
```

To verify the unextracted full ZIP against the supplied checksum, use `Get-FileHash -Algorithm SHA256 MORPH_Submission_Reproducibility.zip` on Windows or `sha256sum MORPH_Submission_Reproducibility.zip` on Linux.

## Recompute the displayed breast contacts

```text
cd SUBMISSION_FINAL/modules/MAIN_CrossTree_Contact_Reproducible
python -m pip install -r requirements.txt
python run_main.py --output results_reproduced
```

The exact counts, frozen cohorts and source geometry are included. The run checks 7,889 candidates and the two display records against the original tables. The output directory must be new or empty. The same directory contains the scoring formula and scientific scope.

## Biological analyses

```text
cd biological_validation
python -m pip install -r reproducibility/requirements.txt
python scripts/portable_numerical_replay.py
python scripts/verify_final.py
```

Use the full archive for `verify_final.py`, which checks the complete frozen dependency set. [Biological validation commands](biological_validation/RUN_COMMANDS.md) specify the six paired feature-condition refits and their environment. Numerical replay uses saved orders and sufficient statistics. Original GEO extraction and patient-level source preparation may require the raw caches and project-specific source path settings.

## R1 programme recovery, thinning and 480-case calibration

Consult the original `requirements.txt`, `refit.py --help`, `score.py`, and `verify.py` in `outputs/biological_reference_validation_20261121/r1_gene_disjoint_robustness/`. Source paths in historical drivers refer to the original execution layout. Use the state-order and response tables for numerical replay and supply the documented original inputs before attempting native refits. The 480-case calibration has a separate `run.py`, `verify.py`, and seed manifest in `outputs/cross_tree_relation_followup_20261124/`.

## Controlled relation simulations

```text
cd relation_simulations
python -m pip install -r requirements.txt
python verify_portable.py
```

`verify_portable.py` uses the complete formal case directories in the full archive. [Simulation commands](relation_simulations/RUN_COMMANDS.md) list pilot, formal A/B/C runs, scoring, figure generation and the compatible C driver. To compute a new run from source, use a fresh working copy with independent output directories; original checkpoint files can cause jobs to be skipped. Policy, seeds, case truth and compatible source snapshots are included.

## Frozen forests and archived given-root benchmarks

Use `FOREST_DATA_INDEX.csv` to locate the exact saved trees and candidate graphs. The frozen breast package includes code, recorded Python dependency versions, and the count-input reconstruction audit. Start from the constructor call chain and use preserved root inputs. The completed catalogue supplies the 2,448 estimates. Exact intermediate order and graph artifacts were not retained for every earlier catalogue refit.

For the archived given-root tests, use the locked case roster, per-instance statistics and available saved model outputs under `deliverables/MORPH_Figure3_v70_240_20261125/`. The original end-to-end research driver covers additional modes beyond this release, including code for source discovery. The archived outputs support scoped numerical auditing of the supplied-root results. The separate 630-cell example preserves its own input identities and reference paths.
## Figure 1 rendering

From `outputs/MORPH_Figure1_highlighted_final_20261127/`, install `requirements.txt`, create the `previews` directory and run `python render_figure1.py` in a working copy. The renderer uses the exact cached programme, path and A/B crop source files. See the [figure README](outputs/MORPH_Figure1_highlighted_final_20261127/README.md).
