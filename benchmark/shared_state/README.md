# Shared-state stress benchmark

This directory deposits the summary used for the synthetic shared-state sensitivity analysis. It is separate from the 240-case matched reconstruction benchmark. The cited recall and precision ranges refer to the true-sharing scenarios. The expression-similar non-sharing control is retained.

[`results/shared_state_recovery.csv`](results/shared_state_recovery.csv) provides the per-case outcomes for 80 B cases, 20 each in the two true-sharing and two non-sharing controls. The frozen B-case roster and generator are shared with [`benchmark/matched_reconstruction/source/`](../matched_reconstruction/source/). This historical audit does not implement the proposed E5 240-case `shared_frac` comparison.
