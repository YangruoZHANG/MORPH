# Controlled cross-tree relation and refinement simulations

These are the 600 cases used for the manuscript A/B/C analyses. The deposited code and configuration preserve the locked generator, frozen detector and refinement sources. We provide the seed roster, case-level metrics, summaries and intervals for each experiment.

```sh
cd benchmark/cross_tree_relations
python -m pip install -r CMI_E_reproducible/requirements.txt -r abc_experiments/requirements-extra.txt
python abc_experiments/generate_cases.py --experiment A --split formal
python abc_experiments/run_experiments.py --experiment A --split formal --workers 4
python abc_experiments/summarize.py --experiment A --split formal
```

Use the recorded Python 3.12.1 environment and repeat with B and C in a working copy. Outputs from new runs are written below `abc_experiments/`. The deposited reference results are under `results/`. The cross-tree significance gate passes `--q-cutoff 0.15` at both scales.

In B, end-to-end collision recall is 7/30 and 5/30. Recall conditional on a correctly detected primary relation is 7/25 and 5/30. In C, guarded refinement corrects 18/30 recoverable and 16/30 ambiguous errors. All 34 accepted swaps were correct within these scenarios. The 42-case five-arm ablation is a separately reported A/B subset.
