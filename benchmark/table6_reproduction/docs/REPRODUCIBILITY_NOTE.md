# Reproducibility note

The archived CSV outputs under `results/` are the manuscript results from the v1 scoring run. Their hashes are recorded in `results/SHA256SUMS.json`. The frozen method predictions and scoring inputs are checksummed in `docs/INPUT_SHA256.json`.

A full scoring run from the bundled inputs completed all 360 method/root fits with status `OK`. It did not replace the archived manuscript table.

The rerun reproduces Coverage, PT, Cordist and Branch F1 to four decimal places. The archived and rerun values for the other two metrics are:

| Method | Topo 1-HIM archived | Topo 1-HIM rerun | Feature-imp archived | Feature-imp rerun |
| --- | ---: | ---: | ---: | ---: |
| MORPH | 1.0000 | 1.0000 | 0.6271 | 0.6384 |
| stLearn | 0.8834 | 0.8973 | 0.3711 | 0.3570 |
| Palantir | 0.3574 | 0.3839 | 0.2878 | 0.2792 |
| scFates | 1.0000 | 1.0000 | 0.4133 | 0.3961 |
| Slingshot | 0.9194 | 0.9309 | 0.3883 | 0.3725 |
| Monocle3 | 0.9771 | 0.9791 | 0.3704 | 0.3569 |
| PAGA+DPT | 0.8985 | 0.9097 | 0.3784 | 0.3680 |
| CellRank+DPT | 0.6532 | 0.7013 | 0.3000 | 0.2938 |
| TSCAN | 0.6317 | 0.6510 | 0.3165 | 0.3123 |

The source benchmark records method-environment versions in `docs/python_versions.json`, but the exact scoring environment used for the archived v1 outputs was not recorded. The available local scoring environment was Python 3.12, NumPy 2.2.4, pandas 2.2.3, SciPy 1.16.0, NetworkX 3.5 and scikit-learn 1.7.1. These records do not identify the cause of the differences.

Until the scoring-environment discrepancy is resolved, cite the archived `results/manuscript_table.csv` for the manuscript values and do not describe the current rerun as an exact regeneration of every Table 6 column.
