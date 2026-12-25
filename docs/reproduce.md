# Reproduction guide

We distinguish result verification, numerical replay and model refitting. Use the locked environments and an isolated copy of the repository for commands that write result files.

## AMCP root selection

The [AMCP implementation](../algorithm/amcp/) has a command-line entry point and seven saved real-data output sets under [`results/amcp/real_data/`](../results/amcp/real_data/). Install `algorithm/amcp/requirements.txt` for the graph-constrained option. A processed H5AD matching the saved run and its original cell IDs are required for an independent rerun; those exact inputs are not deposited here. The MetaCell mappings used by the saved runs are in `algorithm/amcp/cluster_mappings/`.

```sh
python algorithm/amcp/run_root_finder.py --h5ad /path/to/annotated_data.h5ad --dataset-name xenium_breast --n-clusters 64 --clustering-method metacell_file --metacell-dir algorithm/amcp --output-dir /path/to/new_amcp_output
```

The saved outputs support audit of root count, selected IDs, candidate scores and basins. They are not a claim of a completed raw-input replay or independent real-data significance test.

## Breast state forests and programme tests

The exact supplied roots, count matrices, original cell identifiers and state contracts needed by the constructor are in `data/breast/`. The fitted 36 forests and original inputs can be checked with `python docs/verify_release.py`.

```sh
python -m pip install -r requirements.txt
python algorithm/forest/run_morph.py
python algorithm/validation/verify_morph_reconstruction.py
python algorithm/validation/run_programme_catalogue.py --summarize --saved
```

The constructor writes to `outputs/morph_breast_forest/`. The catalogue command recomputes the full family correction from 2,448 saved test records and compares all columns with the deposited table. For the 24 independent original panels, run the same catalogue script with `--view WholeCell` and `--view Nuclear`, then `--summarize`. The 720 prespecified programme tests are read from the deposited table. The complete historical set of intermediate per-refit graphs was not retained.

The measured-panel enrichment and competitive spatial-block tables are recalculated with `python algorithm/validation/run_spatial_enrichment.py`.

## Contacts and biological analyses

| Analysis | Command from repository root | Scope |
| --- | --- | --- |
| Breast candidate contacts | `python modules/candidate_contacts/run_main.py --output outputs/contact_reproduction` | Recalculates and matches 7,889 candidate contacts and two display records using exact counts and fixed cohorts. |
| Reference consistency and matched four-method assays | `python analyses/biological_validation/scripts/portable_numerical_replay.py` | 73 numerical checks from exact statistical inputs. The same directory contains native refit and rescoring commands. |
| R1 gene holdout and molecule thinning | `python analyses/r1_robustness/score.py` | Recomputes statistics from common-state orders, response values, covariates and candidate graphs. `refit.py --mode all` runs the models and thinning. Install the local requirements first. |
| 480 simulated cases | `python analyses/conditional_rank_calibration/run.py simulation` | Repeats the parameter-locked rank calibration. |
| Breast trajectories figure | `python figures/breast_trajectories/render_figure1.py` | Renders the paths, local programme contexts and shared-background comparisons using cached observations. |
| Seven-dataset supplement | `python restore_artifacts.py` | Restores the frozen publication exports byte for byte. The deposited trajectory coordinates, corridor cells and display edges support panel inspection. Full raw-to-export reconstruction requires additional input and source provenance described under data availability. |

## Simulated benchmarks

- [Controlled cross-tree relation simulations](../benchmark/cross_tree_relations/README.md) contains the frozen manuscript generator and locked case rosters for the 240 environment adjustment, 180 collision and 180 refinement cases. Retain all failure and zero-call cases; the earlier cohort must not be interchanged with the V4 A/B/C result sets, and the 480-case conditional-rank calibration uses a different statistic.
- [Event-local CMI-E V4 A/B/C cohort](../benchmark/cmie_abc_v4/) contains a separate 240/180/180-case protocol, generator, frozen inference source, manifests, and saved metrics. The 42-case direct ablation uses this V4 cohort.
- Run `python docs/verify_manuscript_results.py` to verify the [240 supplied-root datasets](../benchmark/matched_reconstruction/) and the designated CMI-E result tables. The [42-case direct ablation](../benchmark/cmie_ablation/) and [shared-state benchmarks](../benchmark/shared_state/) are reported separately; the latter now includes the 80 per-case results.


Original upstream files and remaining limits are listed in [Data availability](../DATA_AVAILABILITY.md). The complete supplementary raw-to-figure lineage, historical original root-discovery implementation and unavailable malignant barcode truth are outside the replayable commands above.
