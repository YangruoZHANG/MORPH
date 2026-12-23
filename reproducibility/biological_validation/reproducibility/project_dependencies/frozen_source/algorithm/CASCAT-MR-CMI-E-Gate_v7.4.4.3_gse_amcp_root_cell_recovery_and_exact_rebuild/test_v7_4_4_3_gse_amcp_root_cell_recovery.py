#!/usr/bin/env python3
"""Contract tests for the v7.4.4.3 recovery gate; no replacement AMCP is tested."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


def load_entry():
    path = Path(__file__).resolve().parents[1] / "run_tme_v7_4_4_3_gse_amcp_root_cell_recovery_and_exact_rebuild.py"
    spec = importlib.util.spec_from_file_location("v7443_entry", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> None:
    entry = load_entry()
    existing_table = Path(__file__)
    status, missing = entry.original_amcp_replay_status([], [], existing_table)
    assert status == "blocked"
    assert "original_AMCP_root_discovery_implementation" in missing
    assert "original_AMCP_root_discovery_configuration_and_random_seed" in missing
    status, missing = entry.original_amcp_replay_status([Path("original.py")], [Path("config.json")], existing_table)
    assert status == "replayable" and not missing
    # The recovery gate must not let a Cxx cluster label act as a cell identifier.
    assignment = pd.DataFrame({"cell_name": ["Cell_1"], "metacell_id": ["MC0000"], "metacell_index": [0]})
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cascat_v7_3_metacell_process as helper
    unresolved = helper.resolve_root_cell_to_metacell_exact("C08", assignment)
    assert unresolved["mapping_method"] == "unresolved_root_cell_missing"
    assert unresolved["exact_metacell_id"] == ""
    print("[PASS] unrecoverable original AMCP is blocked rather than reimplemented")
    print("[PASS] cluster labels remain invalid as root-cell identifiers")


if __name__ == "__main__":
    main()
