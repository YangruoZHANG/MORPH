# Event-local CMI-E A/B/C benchmark, protocol V4

This is the 600-case A/B/C cohort from `MORPH_ABC_Teammate_Handoff`, not the earlier cohort in `benchmark/cross_tree_relations`. Its generator is `NEW_GENERATOR_FROM_PROTOCOL_20261125_V4`; it does not reproduce the missing historical `generate_cmie_datasets_v1.py`. The adjacent [42-case ablation](../cmie_ablation/) selects 24 A and 18 B cases from these manifests. Do not pool the two 600-case cohorts.

## Deposited evidence

- `abc_experiments/generate_cases.py`, `run_experiments.py`, and `summarize.py` are the original entry scripts.
- `CMI_E_reproducible/code/` contains the frozen Phase B scripts. `phase_source/` contains the three Phase C/D files required by the C run.
- `abc_experiments/data/{A,B,C}/formal/seed_manifest.csv` freezes 240, 180, and 180 case IDs, seeds, generator versions, and configuration hashes.
- `abc_experiments/results/{A,B,C}/formal/summary/` has the saved per-case metrics, summary metrics, paired intervals, and completion status. The batch status files record zero failures at 399 permutations.
- `abc_experiments/PROTOCOL_LOCK.json` records source hashes and the *original author's* Python executable path. That absolute path is provenance, not an executable requirement on another machine. Verify its file hashes relative to this directory. The original environment freeze and dependency lists are also included.

Generated H5AD inputs and detector outputs are omitted from Git because the original handoff contains approximately 0.58 GB of case inputs and 0.27 GB of case outputs. Therefore the deposited summaries are saved evidence, while exact independent numerical replay requires running the commands below. No clean-checkout 600-case rerun is claimed here.

## Rerun from this directory

Use Python 3.12.1 and install `CMI_E_reproducible/requirements.txt` plus `abc_experiments/requirements-extra.txt` in an isolated environment. Run in a separate working copy because the scripts create case inputs and results under this directory.

```sh
python abc_experiments/generate_cases.py --experiment A --split formal
python abc_experiments/run_experiments.py --experiment A --split formal --workers 4
python abc_experiments/summarize.py --experiment A --split formal
python abc_experiments/generate_cases.py --experiment B --split formal
python abc_experiments/run_experiments.py --experiment B --split formal --workers 4
python abc_experiments/summarize.py --experiment B --split formal
python abc_experiments/generate_cases.py --experiment C --split formal
python abc_experiments/run_experiments.py --experiment C --split formal --workers 4
python abc_experiments/summarize.py --experiment C --split formal
```

After A and B finish, run `python ../cmie_ablation/run_ablation.py` and `python ../cmie_ablation/summarize_ablation.py` from this directory. The ablation reuses the V4 A/B full and no-env outputs and computes the two additional detector arms.

The old public A experiment had zero FPR in both arms in all 12 strata and measured full-arm recall 0.075, 0.225, and 0.375 across effect levels. This V4 cohort has a different protocol and results. The 480-case conditional-rank calibration and 1,170-case signed-LR audit are separate analyses; neither is a direct rerun of this event-local CMI-E benchmark.
