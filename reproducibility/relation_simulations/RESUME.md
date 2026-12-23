# Resume from this checkpoint

From the project root, use the same recorded Python environment.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$d = 'outputs/cross_trajectory_validation/abc_formal_experiments'
python "$d/run_experiments.py" formal --experiment A --workers 12
python "$d/run_experiments.py" formal --experiment B --workers 12
python "$d/run_transition_refinement.py" formal --workers 12
python "$d/verify_delivery.py"
python "$d/score_results.py"
python "$d/additional_tables.py"
python "$d/make_figures.py"
python "$d/finalize_delivery.py"
python "$d/interpret_results.py"
```

Run each next command only after the previous exits successfully. Keep the existing directories. Completed cases and consensus outputs are reused. Interrupted native scales may rerun with the identical seed and input. Do not use the old plain driver for C, which requires the separately locked transition generator. Do not regenerate locks. The automatic queue is stopped and need not be restarted.
