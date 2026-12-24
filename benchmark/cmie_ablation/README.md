# Direct five-arm CMI-E ablation

The 42-case design draws a fixed subset from the A/B cases in [the cross-tree benchmark](../cross_tree_relations/). The case manifest, modified detector entry points and deposited summaries are included here. After generating formal A and B cases in the neighboring benchmark, run `python run_ablation.py` and `python summarize_ablation.py` in a working copy. Install the parent benchmark requirements first.

The reported estimates use 24 A cases and 18 B cases. The B 11/12 value is primary relation recall. End-to-end collision signature recall is reported for the full B cohort in the separate benchmark.
