# Direct five-arm CMI-E ablation

The 42-case design draws a fixed subset from the A/B cases in [the V4 A/B/C benchmark](../cmie_abc_v4/). The case manifest, modified detector entry points and deposited summaries are included here. The case IDs, seeds, generator versions, and configuration hashes match that benchmark's A/B manifests. After generating and running formal A and B cases in the neighboring benchmark, run `python run_ablation.py` and `python summarize_ablation.py` in a working copy. Install the parent benchmark requirements first. The detailed outputs of the 84 additional detector runs are not deposited; the saved status and summaries do not replace an independent rerun.

The reported estimates use 24 A cases and 18 B cases. The B 11/12 value is primary relation recall. End-to-end collision signature recall is reported for the full B cohort in the separate benchmark.
