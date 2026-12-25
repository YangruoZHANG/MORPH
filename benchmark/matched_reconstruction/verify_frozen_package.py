"""Check frozen source hashes, cohort roster, and deposited matched results."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    lock = json.loads((SOURCE / "PROTOCOL_LOCK.json").read_text(encoding="utf-8-sig"))
    for relative, expected in lock.items():
        path = SOURCE / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative

    roster = rows(SOURCE / "02_SIMULATION_MANIFEST.csv")
    phase_a = [row for row in roster if row["experiment"] == "A"]
    phase_b = [row for row in roster if row["experiment"] == "B"]
    assert len(roster) == 320 and len(phase_a) == 240 and len(phase_b) == 80
    regimes = {row["regime"] for row in phase_a}
    assert len(regimes) == 12
    assert all(sum(row["regime"] == regime for row in phase_a) == 20 for regime in regimes)

    per_case = rows(ROOT / "results/recomputed_per_instance.csv")
    cases = {row["case"] for row in per_case}
    assert len(cases) == 240
    assert all(
        {row["method"] for row in per_case if row["case"] == case} == {"MORPH", "Root-MSF"}
        for case in cases
    )
    summary = rows(ROOT / "results/overall_summary.csv")
    rho = next(row for row in summary if row["metric"] == "rho")
    assert int(rho["n_planned"]) == 240 and int(rho["n_paired"]) == 239
    for field, expected in (
        ("morph_mean", 0.8002385149510752),
        ("root_msf_mean", 0.7440994233547831),
        ("paired_mean_difference", 0.056139091596292115),
    ):
        assert math.isclose(float(rho[field]), expected, abs_tol=1e-12), field

    print("Frozen hashes, 240/80 roster, and deposited 240-case rho summary verified.")


if __name__ == "__main__":
    main()
