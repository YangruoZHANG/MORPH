# MORPH | Submission reproducibility materials

We provide code, analysis inputs, observed results and figure source data for the selected MORPH submission analyses. The results are organized by experiment and are tied to the frozen inputs and output tables used in the study. This distribution uses supplied roots for construction and contains the evaluation code specific to the analyses listed below.

[中文说明](README.zh-CN.md) · [Reproduction commands](REPRODUCE.md) · [Data sources and availability](DATA_AVAILABILITY.md) · [Results index](RESULTS_INDEX.csv)

## Contents

| Analysis | Entry point | Evidence provided |
| --- | --- | --- |
| Xenium breast trajectories | `FOREST_DATA_INDEX.csv`, `SUBMISSION_FINAL/` | Whole-cell and nuclear counts, cell–state membership, fixed source inputs, candidate graphs, parents, pseudotime and audit tables for 18 region–identity combinations across two count views. The displayed whole-cell R0 stromal, R1 B-cell and R2 malignant epithelial trajectories contain 2,599, 439 and 8,298 states, respectively. |
| Functional validation | `ADDITIONAL_1728_TESTS_INDEX.csv`, `.../ensemble/complete_catalog/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv` | 2,448 tests from 34 programmes, 18 region–identity combinations, two count views and two methods. The 720 previously tabulated keys are contained in this family. The other 1,728 results cover 24 programmes. |
| Figure panels and seven-dataset supplementary trajectories | `outputs/MORPH_Figure1_highlighted_final_20261127/`, `SUBMISSION_FINAL/outputs/Supplement_all_dataset_trajectories/` | Highlighted-programme Figure 1 panels, spatial comparison and supplementary trajectory exports. Local panel numbering and manuscript numbering can differ. The seven-dataset exports retain their original construction provenance. |
| Biological reference analyses | [Biological validation](biological_validation/README.md) | External effect and sample audits, fixed-marker comparisons, structural-branch and intermediate-state results, matched four-method fit outputs, and replay code. We retain negative findings, unavailable analyses and fit failures. |
| R1 marker holdout and molecule thinning | `outputs/biological_reference_validation_20261121/r1_gene_disjoint_robustness/` | Six-marker exclusion, paired method orders and responses, covariates, spatial block tests and 8 seeds per view. The 429 whole-cell and 384 nuclear common-state comparisons differ from the 438 and 412 effective states in the historical MORPH-only fits. |
| Descriptive cross-tree contacts | `SUBMISSION_FINAL/modules/MAIN_CrossTree_Contact_Reproducible/` | Independently executable reconstruction of 7,889 candidates and the two displayed CXCL12/CXCR4 and CD274/PDCD1 contacts. |
| Conditional-rank calibration | `outputs/cross_tree_relation_followup_20261124/` | 480 seeds, case-level simulation outputs, paired summaries, and exploratory tissue analyses associated with the contact display. |
| Controlled cross-tree simulations | [Relation simulations](relation_simulations/README.md) | 240 environment-adjustment cases, 180 collision signature cases and 180 local topology refinement cases, including frozen sources, inputs, truth, calls and refinement audits in the full archive. |
| Given-root benchmark evidence | `deliverables/MORPH_Figure3_v70_240_20261125/` | Archived 240-case paired and 80-case shared-state results and a separate 630-cell example. These records preserve the original simulation identifiers and are distinct from the construction figure used in other versions of the manuscript. |

## Reproduction levels

1. **File verification.** `FILE_MANIFEST.csv` lists relative paths, lengths and SHA-256 checksums. Run `python verify_package.py` from the root after extraction. This command validates bytes and does not fit a model.
2. **Numerical replay.** Use the packaged analysis-level inputs and saved orders to regenerate applicable tables without refitting the methods. The contacts reproducer computes candidates directly from the packaged count matrix.
3. **Native refit or simulation.** Use a separate working copy and the module-specific environments and frozen configurations linked in [REPRODUCE.md](REPRODUCE.md). Determine applicability from the module’s documented input and dependency requirements. We preserve the original datasets and output tables as references.

## Interpretation

MORPH orders observed states conditionally on each supplied source ensemble. Pseudotime reflects that ordering and does not establish prospective ancestry. The R1 external endpoint comparisons assess expression-direction concordance. R0 stromal and R2 epithelial comparisons retain mixed and negative findings and differences in available biological designs. The six-marker R1 experiment and the later three-cohort, fourteen-gene experiment use different locked feature sets and denominators. The matched CellRank-on-DPT and PAGA+DPT runs can share the same DPT order. CellRank terminal GPCCA for R2 remains a documented failure.

The two tissue contacts are descriptive candidates. Exploratory tissue association and the controlled CMI-E simulations address separate analyses. A full formal CMI-E call and refinement on the indicated breast contact inventory remain `NOT_RUN`. GSE195861 also remains `NOT_RUN` for malignant-state validation because a usable author-annotated malignancy-to-barcode mapping was unavailable. Some historical panel refits retain complete test tables without every intermediate per-state ordering and candidate graph.

## Distribution

The full archive includes locally retained raw matrices, molecules, reference caches and detailed simulation records. The GitHub tree publishes source, portable inputs, tables and selected figure files, with [source records and checksums](DATA_AVAILABILITY.md) for inputs supplied separately. Some frozen dependencies and results retain historical component names to preserve executable imports, paths and provenance.
