# Controlled cross-tree relation simulations

We provide the 600 formal case results and the generators, frozen method sources, seeds, scoring code and statistical summaries. Run the following commands in a working copy after installing `requirements.txt`.

```sh
python -m pip install pytest
python -m pytest -q test_scoring.py
python run_experiments.py pilot --experiment A --workers 1 --limit 1
python run_experiments.py pilot --experiment B --workers 1 --limit 1
python run_C_compatible.py pilot --workers 6
```

Use fresh output directories for formal runs. Repeat the A and B commands with `formal` and without `--limit`. Use `python run_C_compatible.py formal --workers 6` for C. Run `python verify_portable.py`, `python score_results.py`, `python additional_tables.py` and `python make_figures.py` once all formal case directories exist. Public per-relation and per-instance tables are under `analysis/`. Full formal execution creates the corresponding native case files needed by the verifier.

The simulation results retain missed relations, wrong signs, collision failures and abstentions. These cases are separate from the observed breast contact display.
