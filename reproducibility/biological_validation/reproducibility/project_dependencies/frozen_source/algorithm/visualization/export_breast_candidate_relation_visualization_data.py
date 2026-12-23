from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


TYPE_COLORS = {
    "promotion": "#2A9D8F",
    "inhibition": "#C44E52",
    "collision": "#7A5195",
}


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def relation_id(frame: pd.DataFrame) -> pd.Series:
    return frame["source_root"].astype(str) + "_to_" + frame["receiver_root"].astype(str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frozen breast candidate-relation visualization tables.")
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    package = args.package_root.expanduser().resolve()
    p6 = package / "results" / "NicheForest_paper_frozen_candidate" / "P6_frozen_breast"
    out = (args.output or package / "source_data" / "breast_candidate_relations").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    audit_path = p6 / "P6_RELATION_ABSTENTION_AUDIT.csv"
    consensus_path = p6 / "phase_b_consensus" / "PHASE_B_CMI_E_EVIDENCE.csv"
    scale_paths = {
        "0.65": p6 / "phase_b_scale065" / "PHASE_B_CMI_E_EVIDENCE.csv",
        "0.80": p6 / "phase_b_scale080" / "PHASE_B_CMI_E_EVIDENCE.csv",
    }
    audit = pd.read_csv(audit_path)
    consensus = pd.read_csv(consensus_path)
    audit.insert(0, "relation_id", relation_id(audit))
    audit.insert(1, "display_label", audit["source_root"] + " -> " + audit["receiver_root"])
    audit["candidate_status"] = "tested_candidate_not_formally_called"
    audit["formal_call"] = as_bool(audit["is_called"])
    audit["display_line_style"] = np.where(audit["formal_call"], "solid", "dashed")
    audit["display_alpha"] = np.where(audit["formal_call"], 0.95, 0.42)
    audit["display_color"] = audit["event_type"].map(TYPE_COLORS).fillna("#7B858E")
    audit.to_csv(out / "BREAST_CANDIDATE_RELATIONS_OVERVIEW.csv", index=False, encoding="utf-8-sig")

    evidence_channels = [
        ("raw_dependency", "higher_support"),
        ("environment_adjusted_dependency", "higher_support"),
        ("environment_drop", "diagnostic_not_direct_support"),
        ("environment_trust", "higher_support"),
        ("environment_conflict", "higher_conflict"),
        ("oof_predictive_gain", "positive_support"),
        ("program_specificity_margin", "positive_support"),
        ("multiscale_localized_branch_support_fraction", "higher_support"),
    ]
    long_rows: list[dict] = []
    for channel, direction in evidence_channels:
        values = pd.to_numeric(audit[channel], errors="coerce")
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        z = (values - mean) / std if std > 0 else pd.Series(np.zeros(len(values)), index=values.index)
        for idx, row in audit.iterrows():
            long_rows.append(
                {
                    "relation_id": row["relation_id"],
                    "display_label": row["display_label"],
                    "source_root": row["source_root"],
                    "receiver_root": row["receiver_root"],
                    "candidate_type": row["event_type"],
                    "channel": channel,
                    "raw_value": values.iloc[idx],
                    "within_channel_zscore": z.iloc[idx],
                    "support_direction": direction,
                    "formal_call": bool(row["formal_call"]),
                }
            )
    pd.DataFrame(long_rows).to_csv(
        out / "BREAST_CANDIDATE_RELATION_EVIDENCE_LONG.csv", index=False, encoding="utf-8-sig"
    )

    gate_specs = [
        ("primary_q_le_0.15", pd.to_numeric(audit["primary_channel_q"], errors="coerce") <= 0.15),
        ("scale065_called", as_bool(audit["scale065_called"])),
        ("scale080_called", as_bool(audit["scale080_called"])),
        ("direction_consistent", as_bool(audit["scale_direction_consistent"])),
        ("branch_consistent", as_bool(audit["scale_branch_consistent"])),
        ("localization_support_pass", as_bool(audit["localization_support_pass"])),
        ("positive_oof_predictive_gain", pd.to_numeric(audit["oof_predictive_gain"], errors="coerce") > 0),
        ("positive_program_specificity", pd.to_numeric(audit["program_specificity_margin"], errors="coerce") > 0),
        ("formal_call", audit["formal_call"]),
        ("refinement_eligible", as_bool(audit["refinement_eligible"])),
    ]
    gate_rows: list[dict] = []
    for gate, passed in gate_specs:
        for idx, row in audit.iterrows():
            gate_rows.append(
                {
                    "relation_id": row["relation_id"],
                    "display_label": row["display_label"],
                    "candidate_type": row["event_type"],
                    "gate": gate,
                    "passed": bool(passed.iloc[idx]),
                    "plot_value": int(bool(passed.iloc[idx])),
                }
            )
    pd.DataFrame(gate_rows).to_csv(
        out / "BREAST_CANDIDATE_RELATION_GATES_LONG.csv", index=False, encoding="utf-8-sig"
    )

    consensus.insert(0, "relation_id", relation_id(consensus))
    event_columns = [
        "relation_id", "source_root", "receiver_root", "event_type", "affected_branch",
        "source_window_start", "source_window_end", "receiver_window_start", "receiver_window_end",
        "significance_window_start", "significance_window_end", "localized_support_n_cells",
        "localized_branch_support_n_cells", "localized_branch_support_fraction",
        "localized_support_unit_ids", "localized_support_cell_ids", "positivity_overlap",
        "contact_quantile", "contact_radius", "n_receiver_cells", "is_called",
        "refinement_eligible", "decision_reason",
    ]
    consensus[[c for c in event_columns if c in consensus.columns]].to_csv(
        out / "BREAST_CANDIDATE_RELATION_EVENT_WINDOWS.csv", index=False, encoding="utf-8-sig"
    )

    scale_frames = []
    scale_columns = [
        "relation_id", "scale", "source_root", "receiver_root", "event_type", "affected_branch",
        "raw_dependency", "environment_adjusted_dependency", "environment_drop",
        "environment_trust", "environment_conflict", "oof_predictive_gain",
        "program_specificity_margin", "localized_branch_support_fraction", "primary_channel_q",
        "signature_channel_q", "is_called", "decision_reason",
    ]
    for scale, path in scale_paths.items():
        frame = pd.read_csv(path)
        frame.insert(0, "relation_id", relation_id(frame))
        frame.insert(1, "scale", scale)
        scale_frames.append(frame[[c for c in scale_columns if c in frame.columns]])
    pd.concat(scale_frames, ignore_index=True).to_csv(
        out / "BREAST_CANDIDATE_RELATION_SCALE_EVIDENCE.csv", index=False, encoding="utf-8-sig"
    )

    types = pd.DataFrame({"relation_type": ["promotion", "inhibition", "collision"]})
    candidate_counts = audit.groupby("event_type").size()
    formal_counts = audit[audit["formal_call"]].groupby("event_type").size()
    types["candidate_count"] = types["relation_type"].map(candidate_counts).fillna(0).astype(int)
    types["formal_call_count"] = types["relation_type"].map(formal_counts).fillna(0).astype(int)
    types["display_color"] = types["relation_type"].map(TYPE_COLORS)
    types.to_csv(out / "BREAST_RELATION_TYPE_SUMMARY.csv", index=False, encoding="utf-8-sig")

    shutil.copy2(audit_path, out / "ORIGINAL_P6_RELATION_ABSTENTION_AUDIT.csv")
    shutil.copy2(consensus_path, out / "ORIGINAL_PHASE_B_CONSENSUS_CMI_E_EVIDENCE.csv")

    readme = """# Frozen breast candidate-relation visualization data

These tables contain six tested directed root pairs. They are candidate relation
hypotheses, not formal relation calls. The frozen breast result has zero formal
promotion, inhibition, or collision calls and zero refinement-eligible events.

Recommended rendering:

- use `display_color`, dashed lines, and `display_alpha` from the overview table;
- label the network `candidate cross-tree evidence` or `tested relation hypotheses`;
- use the evidence-long table for a channel heatmap;
- use the gates-long table for a binary pass/fail matrix;
- use event-windows and scale-evidence tables for localized insets;
- do not use solid arrows or the word `detected` for these six breast pairs.

Candidate counts are four promotion-like, two inhibition-like, and zero
collision-like. All formal-call counts are zero.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
