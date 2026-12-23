# Reproduce the approved Phase B/C/D experiments

Use the recorded environment/requirements. Source hashes and protocols are
immutable. To actually refit, put code/config/source in a NEW working directory
without existing formal/pilot results. Completed case STATUS files are skipped.

```
python run_experiments.py pilot --experiment A --workers 12
python run_experiments.py pilot --experiment B --workers 12
python run_C_compatible.py pilot --workers 12
python run_experiments.py formal --experiment A --workers 12
python run_experiments.py formal --experiment B --workers 12
python run_C_compatible.py formal --workers 12
python verify_portable.py
python score_results.py
python additional_tables.py
python make_figures.py
python finalize_delivery.py --reports-only
python interpret_results.py
```

For the original ten saved logging failures, use repair_refinement_audit.py;
it resumes only failed C refinements and asserts original input/evidence hashes.
It does not rerun the detector or change model statistics. The original frozen
driver/generator stays untouched; run_C_compatible.py supplies missing audit-only
metadata. Full saved native commands are provenance paths from the original
machine; the wrappers generate current-machine paths in a new working copy.
verify_results.py is the original path-normalization-limited historical checker;
use verify_delivery.py in the project or verify_portable.py in this archive.
