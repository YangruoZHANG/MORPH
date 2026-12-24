"""Verify the deposited manuscript benchmark claims from the exact source tables."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ABC = ROOT / "benchmark/cmie_abc_v4"


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    lock = json.loads((ABC / "abc_experiments/PROTOCOL_LOCK.json").read_text(encoding="utf-8-sig"))
    assert lock["algorithm_parameters"]["q_cutoff"] == 0.15
    for path, expected in lock["files"].items():
        assert hashlib.sha256((ABC / path).read_bytes()).hexdigest() == expected, path
    results = {}
    manifests = {}
    for letter, n in (("A", 240), ("B", 180), ("C", 180)):
        results[letter] = rows(ABC / f"abc_experiments/results/{letter}/formal/summary/per_case_metrics.csv")
        manifests[letter] = {(r["case_id"], r["seed"]) for r in rows(ABC / f"abc_experiments/data/{letter}/formal/seed_manifest.csv")}
        assert len(manifests[letter]) == n
        assert {(r["case_id"], r["seed"]) for r in results[letter]} == manifests[letter]
    for scenario, corrected in (("recoverable_error", 18), ("ambiguous_error", 16)):
        selected = [r for r in results["C"] if r["scenario"] == scenario and r["method"] == "full_morph"]
        assert len(selected) == 30
        assert sum(float(r["correction_recall"]) for r in selected) == corrected
        assert sum(int(r["n_added"]) for r in selected) == corrected
        assert all(float(r["swap_precision"]) == 1 for r in selected if r["swap_precision"])
    controls = [r for r in results["C"] if r["method"] == "full_morph" and
                r["scenario"] not in {"recoverable_error", "ambiguous_error"}]
    assert len(controls) == 120 and sum(int(r["n_added"]) for r in controls) == 0

    for scenario, hits, detected in (("promotion_collision", 7, 25), ("inhibition_collision", 5, 30)):
        selected = [r for r in results["B"] if r["scenario"] == scenario and r["method"] == "full"]
        assert len(selected) == 30
        assert sum(float(r["collision_recall"]) for r in selected) == hits
        assert sum(float(r["primary_correct"]) for r in selected) == detected

    ablation = ROOT / "benchmark/cmie_ablation"
    subset = rows(ablation / "ABLATION_CASE_MANIFEST.csv")
    assert len(subset) == 42
    assert all((r["case_id"], r["seed"]) in manifests[r["ablation_experiment"]] for r in subset)
    scores = {(r["experiment"], r["arm"]): r for r in rows(ablation / "summary/summary_metrics.csv")}
    for e, method, tp, fp in (
        ("A", "full_cmi_e", 32, 0), ("A", "no_environment_adjustment", 28, 0),
        ("A", "no_local_microenvironment", 0, 0), ("A", "no_spatially_restricted_null", 34, 1),
        ("B", "full_cmi_e", 11, 0), ("B", "no_environment_adjustment", 11, 2),
    ):
        assert (int(scores[e, method]["tp"]), int(scores[e, method]["fp"])) == (tp, fp)

    data = ROOT / "benchmark/matched_reconstruction/results"
    instances = {}
    for r in rows(data / "recomputed_per_instance.csv"):
        instances.setdefault(r["case"], {})[r["method"]] = r
    assert len(instances) == 240
    for row in rows(data / "overall_summary.csv"):
        key = row["metric"]
        paired = [(float(methods["MORPH"][key]), float(methods["Root-MSF"][key]))
                  for methods in instances.values()
                  if methods["MORPH"][key] and methods["Root-MSF"][key]]
        paired = [(a, b) for a, b in paired if math.isfinite(a) and math.isfinite(b)]
        assert len(paired) == int(row["n_paired"]), key
        delta = [a-b for a,b in paired]
        assert math.isclose(mean(delta), float(row["paired_mean_difference"]), abs_tol=1e-12), key
    print("Verified the 600-case roster and lock, B/C counts, 42-case subset and 240 paired benchmark summaries.")


if __name__ == "__main__":
    main()
