# Frozen 240/80 benchmark runtime

This directory contains the 240 matched supplied-root cases and the separate 80-case shared-state cohort described in `source/00_PROTOCOL_FROZEN.md`. The cohorts are not pooled. The archived inputs and score tables remain under `results/`; this package adds the runtime source needed to regenerate inputs, fit MORPH and matched Root-MSF, and recompute scores. New fit artifacts go to the ignored `run_outputs/` directory.

## Frozen source layout

- `source/run_all.py`: adapter entry point; MORPH and Root-MSF share observed inputs, supplied roots, candidate graph, and regional support.
- `source/analyze.py`: scorer and summary generator for per-root, per-case, regime, and shared-state outputs.
- `source/frozen_v70/`: archived v70 support, graph, multipath, branch-label, and native-method modules used by the adapter.
- `source/amcp_reference/`: archival AMCP reference used only in the exploratory root-discovery stage. It is not represented as the canonical implementation behind manuscript AMCP results.
- `source/registered_simulator.py`: registered legacy simulator whose `grid_conditions()` defines the 12 A regimes.
- `source/PROTOCOL_LOCK.json`: SHA-256 hashes for the protocol, roster, and packaged Python sources. `source/SOURCE_PROVENANCE.md` records source locations and original hashes.

Frozen wrappers retain their archived internals. Historical workstation-only independence audits are not included because they require external raw archives and old project directories.

## Environment

The archived run used Python 3.13.9 and the versions in `source/RUNTIME.json`. Install `requirements.txt` for the core MORPH/Root-MSF and AMCP-reference lanes. Install `requirements-native.txt` as well to attempt CellRank, Palantir, and stLearn. Method-level failures under locked settings are kept in the run outputs.

## Commands

From the repository root, verify the source and deposited headline results:

```sh
python benchmark/matched_reconstruction/verify_frozen_package.py
```

Regenerate the primary 240/80 core comparison and summaries:

```sh
python benchmark/matched_reconstruction/source/run_all.py --stage core --workers 6
python benchmark/matched_reconstruction/source/analyze.py
python benchmark/matched_reconstruction/verify_frozen_package.py
```

Run optional native-method and exploratory AMCP-reference lanes for all 320 cases with `--stage all`. This takes substantially longer and requires `requirements-native.txt`.

To regenerate one exact observed input in a separate directory and compare its digest with the archived manifest:

```sh
python benchmark/matched_reconstruction/generate_input.py A_sep_K2_00 --output /tmp/morph_A_sep_K2_00
```

`verify_frozen_package.py` checks source hashes, the 240/80 cohort roster, and the saved 240-case headline summary. It does not fit any datasets. A full core run writes raw predictions and recomputed summaries to the ignored `run_outputs/` directory; the deposited `results/` tables remain intact.

## Scope and interpretation

A uses 240 supplied-root matched datasets. B is a separate 80-case shared-state stress cohort. AMCP root discovery is an exploratory no-time-column reference diagnostic; its outputs do not validate the approved manuscript AMCP implementation. The primary supplied-root comparison does not measure root discovery.
