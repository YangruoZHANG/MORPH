# Reproduction commands (PowerShell)

From this finalization directory (or its extracted copy), use Python 3.13.9 matching reproducibility/PACKAGE_VERSIONS.json:

```powershell
python -m pip install -r reproducibility/requirements.txt
python scripts/portable_numerical_replay.py
python scripts/verify_final.py
```

The numerical replay does not access the original repository and does not refit any method. To recompute the existing full statistics from packaged orders, run in a separate copy: remove that copy's controlled_statistics/*/*/COMPLETE.json flags, then:

```powershell
python scripts/controlled_score.py
```

Full same-roster native refits are optional, costly, and unnecessary to inspect these results. In a separate copy only, move the target copied controlled_fits job directory elsewhere (the driver otherwise resumes/skips COMPLETE jobs), then run each desired condition and cohort:

```powershell
python scripts/controlled_fit.py --cohort R0-b0 --condition full_features
python scripts/controlled_fit.py --cohort R0-b0 --condition held14
python scripts/controlled_fit.py --cohort R1-b0 --condition full_features
python scripts/controlled_fit.py --cohort R1-b0 --condition held14
python scripts/controlled_fit.py --cohort R2-b0 --condition full_features
python scripts/controlled_fit.py --cohort R2-b0 --condition held14
python scripts/controlled_score.py
python scripts/final_figures.py
python scripts/final_comparison_figures.py
```

Do not run --prepare outside the original project: this one-time extraction requires original raw matrices and is already captured as packaged sparse counts/operators. Fitting and scoring fallback to packaged dependencies when original paths are absent. A JIT-only amendment for R2 is retained. CellRank GPCCA may time out; record native failure rather than asserting success from DPT availability. Cache directories are not science inputs and are excluded from the ZIP. Source/dataset reruns that genuinely require large original raw GEO/molecule files remain provenance-guided original-project tasks; this package contains exact stage-level raw count sufficient statistics and minimal numerical replay inputs, not a claim that every historical extraction can be rerun without downloading its original data.
