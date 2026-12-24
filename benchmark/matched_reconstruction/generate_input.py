"""Regenerate an exact input for the matched reconstruction or shared-state study."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "source"
sys.path.insert(0, str(SOURCES))
import simulations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Case ID in source/02_SIMULATION_MANIFEST.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an empty output path that does not exist yet.")

    names = {"make_multiorigin_spatial.py": "registered_simulator.py"}
    hashes = json.loads((SOURCES / "PROTOCOL_LOCK.json").read_text())
    for old_path, expected in hashes.items():
        name = Path(old_path).name
        source = SOURCES / names.get(name, name)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, source
    simulations.LEGACY = SOURCES / "registered_simulator.py"
    seed_roster = pd.read_csv(SOURCES / "02_SIMULATION_MANIFEST.csv")
    pd.testing.assert_frame_equal(seed_roster, simulations.locked_roster(), check_dtype=False)
    case = seed_roster.loc[seed_roster.case.eq(args.case)]
    if len(case) != 1:
        parser.error(f"Unknown case ID {args.case!r}.")
    regenerated = simulations.write_case(next(case.itertuples(index=False)), args.output)
    expected = pd.read_csv(SOURCES / "generated_input_manifest.csv").set_index("case").loc[args.case]
    for field, value in regenerated.items():
        assert value == expected[field], (field, value, expected[field])
    print(f"Generated {args.case}; observed input SHA-256 matches the deposited manifest.")


if __name__ == "__main__":
    main()
