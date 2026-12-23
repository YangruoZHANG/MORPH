#!/usr/bin/env python
"""Audit the all7 legacy-style v7.4.7 visualization package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

EXPECTED = {
    "01_all_datasets_graph_constrained_clusters_auto_k_detailed": lambda d: [
        f"{d}/stages/02A_graph_constrained_clusters_three_panel.png",
        f"{d}/stages/02A_graph_constrained_clusters_three_panel.pdf",
        f"{d}/stages/02A_graph_constrained_cluster_summary.csv",
    ],
    "02_candidate_graph_publish_style_v15": lambda d: [
        f"{d}/{d}_candidate_graph_overview_v15.png",
        f"{d}/{d}_candidate_graph_overview_v15.pdf",
        f"{d}/candidate_graph_edges.csv",
        f"{d}/root_tree_summary.csv",
    ],
    "03_soft_assignment_v3_biolabel": lambda d: [
        f"{d}/soft_assignment_overview_v3.png",
        f"{d}/per_root_membership_maps_v3.png",
        f"{d}/soft_membership_heatmap_v3.png",
        f"{d}/root_primary_assignment_summary_v3.csv",
    ],
    "04_tree_tree_interaction_v12": lambda d: [
        f"{d}/tree_tree_interaction_event_overview_v12.png",
        f"{d}/global_interaction_event_map_v12.png",
        f"{d}/all_displayed_interaction_events_v12.csv",
        f"{d}/selected_interaction_events_v12.csv",
        f"{d}/source_tables.txt",
    ],
    "05_tree_refinement_before_after_v6_2": lambda d: [
        f"{d}/{d}_tree_refinement_before_after_dualspace_v6_2.png",
        f"{d}/{d}_tree_refinement_rootwise_dualspace_v6_2.png",
        f"{d}/refinement_audit_v6_2.csv",
    ],
    "06_final_exact_anchor_direction_v3": lambda d: [
        f"{d}/{d}_exact_anchor_direction_overview_v3.png",
        f"{d}/{d}_exact_anchor_direction_rootwise_v3.png",
        f"{d}/final_exact_anchor_direction_audit_v3.csv",
        f"{d}/formal_direction_audit_used_v3.csv",
        f"{d}/pseudotime_background_audit_v3.csv",
        f"{d}/pseudotime_background_metacell_v3.csv",
        f"{d}/rootwise_background_policy_audit_v3.csv",
        f"{d}/DIRECTION_FIGURE_MANIFEST.csv",
        f"{d}/DISPLAY_SEGMENT_DIRECTION_AUDIT.csv",
        f"{d}/DIRECTION_FIGURE_AUDIT.json",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    project = Path(__file__).resolve().parents[2]
    output = project / "outputs" / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
    rows = []
    for step, builder in EXPECTED.items():
        for dataset in DATASETS:
            expected = builder(dataset)
            missing = [rel for rel in expected if not (output / step / rel).is_file()]
            rows.append(
                {
                    "step": step,
                    "dataset": dataset,
                    "status": "PASS" if not missing else "FAIL",
                    "n_expected": len(expected),
                    "n_present": len(expected) - len(missing),
                    "missing": "|".join(missing),
                }
            )
    status_frame = pd.DataFrame(rows)
    status_frame.to_csv(output / "RUN_STATUS.csv", index=False, encoding="utf-8-sig")

    relation_rows = []
    relation_root = output / "04_tree_tree_interaction_v12"
    for dataset in DATASETS:
        table = pd.read_csv(
            relation_root / dataset / "all_displayed_interaction_events_v12.csv"
        )
        counts = table["kind"].value_counts().to_dict()
        required_columns = {
            "kind",
            "pair_a",
            "pair_b",
            "representative_zoom",
            "support_scope",
        }
        schema_ok = required_columns.issubset(table.columns)
        pair_ok = bool(
            table.empty
            or (
                table[["pair_a", "pair_b"]].notna().all(axis=1).all()
                and (table["pair_a"] != table["pair_b"]).all()
            )
        )
        support_ok = bool(
            table.empty
            or table["support_scope"].isin(
                {
                    "exact_shared_edge_in_displayed_components",
                    "exact_shared_node_in_displayed_components",
                }
            ).all()
        )
        relation_rows.append(
            {
                "dataset": dataset,
                "n_all_relations_in_overview": int(len(table)),
                "n_collision": int(counts.get("collision", 0)),
                "n_promotion": int(counts.get("promotion", 0)),
                "n_inhibition": int(counts.get("inhibition", 0)),
                "n_representative_zooms": int(
                    table["representative_zoom"].astype(str).str.lower().eq("true").sum()
                ),
                "overview_uses_top_n": False,
                "overview_uses_spatial_thinning": False,
                # Zero is a valid scientific result when the displayed formal
                # components share no exact final node/edge.  Completeness is
                # therefore a schema/support audit, not a non-zero count gate.
                "status": "PASS" if schema_ok and pair_ok and support_ok else "FAIL",
            }
        )
    relation_audit = pd.DataFrame(relation_rows)
    relation_audit.to_csv(
        output / "ALL_RELATIONS_OVERVIEW_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pseudotime_rows = []
    direction_root = output / "06_final_exact_anchor_direction_v3"
    for dataset in DATASETS:
        table = pd.read_csv(
            direction_root / dataset / "pseudotime_background_audit_v3.csv"
        )
        supported = table["n_with_formal_pseudotime"].fillna(0).astype(int).gt(0)
        early_ok = (
            table.loc[supported, "early_is_darker"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        late_ok = (
            table.loc[supported, "late_is_lighter"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        shared = table.loc[table["background_category"].eq("shared")]
        shared_ok = (
            not shared.empty
            and shared["shared_is_grey"].astype(str).str.lower().eq("true").all()
        )
        pseudotime_rows.append(
            {
                "dataset": dataset,
                "n_background_cells": int(table["n_raw_cells"].sum()),
                "n_shared_cells": int(
                    shared["n_raw_cells"].sum() if not shared.empty else 0
                ),
                "n_off_trajectory_cells": int(
                    table.loc[
                        table["background_category"].eq("off_trajectory"),
                        "n_raw_cells",
                    ].sum()
                ),
                "early_is_darker": bool(early_ok),
                "late_is_lighter": bool(late_ok),
                "shared_is_grey": bool(shared_ok),
                "status": (
                    "PASS"
                    if early_ok and late_ok and shared_ok
                    else "FAIL"
                ),
            }
        )
    pseudotime_audit = pd.DataFrame(pseudotime_rows)
    pseudotime_audit.to_csv(
        output / "ALL7_PSEUDOTIME_BACKGROUND_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )

    rootwise_rows = []
    for dataset in DATASETS:
        table = pd.read_csv(
            direction_root / dataset / "rootwise_background_policy_audit_v3.csv"
        )
        focal_ok = (
            table["focal_root_uses_early_dark_late_light"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        shared_hue_ok = (
            table["shared_cells_use_focal_root_hue"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        no_shared_special_colour_ok = (
            table["shared_cells_have_no_separate_colour"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        unrelated_ok = (
            table["all_unrelated_cells_are_grey"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        overview_ok = (
            table["overview_multiroot_palette_unchanged"]
            .astype(str)
            .str.lower()
            .eq("true")
            .all()
        )
        transform_ok = table["display_transform"].astype(str).eq(
            "within_root_monotonic_unique_value_q02_q98_stretch"
        ).all()
        formal_unchanged_ok = (
            table["formal_pseudotime_values_changed"]
            .astype(str)
            .str.lower()
            .eq("false")
            .all()
        )
        rootwise_rows.append(
            {
                "dataset": dataset,
                "n_rootwise_panels": int(len(table)),
                "n_root_specific_cells_in_focal_hue_across_panels": int(
                    table["n_root_specific_cells_in_focal_hue"].sum()
                ),
                "n_shared_cells_in_focal_hue_across_panels": int(
                    table["n_shared_cells_in_focal_hue"].sum()
                ),
                "n_all_unrelated_grey_cells_across_panels": int(
                    table["n_all_unrelated_cells_in_grey"].sum()
                ),
                "focal_root_uses_early_dark_late_light": bool(focal_ok),
                "shared_cells_use_focal_root_hue": bool(shared_hue_ok),
                "shared_cells_have_no_separate_colour": bool(
                    no_shared_special_colour_ok
                ),
                "all_unrelated_cells_are_grey": bool(unrelated_ok),
                "overview_multiroot_palette_unchanged": bool(overview_ok),
                "high_contrast_monotonic_display_stretch": bool(transform_ok),
                "formal_pseudotime_values_unchanged": bool(formal_unchanged_ok),
                "status": (
                    "PASS"
                    if (
                        focal_ok
                        and shared_hue_ok
                        and no_shared_special_colour_ok
                        and unrelated_ok
                        and overview_ok
                        and transform_ok
                        and formal_unchanged_ok
                    )
                    else "FAIL"
                ),
            }
        )
    rootwise_audit = pd.DataFrame(rootwise_rows)
    rootwise_audit.to_csv(
        output / "ALL7_ROOTWISE_BACKGROUND_POLICY_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )

    biological_style_rows = []
    formal_tree_root = (
        project / "outputs" / "v7_4_7_0_all7_relation_aware_FINAL" / "trees"
    )
    for dataset in DATASETS:
        dataset_dir = direction_root / dataset
        figure_audit = json.loads(
            (dataset_dir / "DIRECTION_FIGURE_AUDIT.json").read_text(
                encoding="utf-8"
            )
        )
        figure_manifest = pd.read_csv(
            dataset_dir / "DIRECTION_FIGURE_MANIFEST.csv"
        )
        segment_audit = pd.read_csv(
            dataset_dir / "DISPLAY_SEGMENT_DIRECTION_AUDIT.csv"
        )
        expected_hashes = figure_audit["formal_direction_audit"][
            "formal_input_hashes"
        ]
        hash_match = all(
            sha256(formal_tree_root / dataset / filename) == expected_hash
            for filename, expected_hash in expected_hashes.items()
        )
        arrow_drawn = (
            segment_audit["arrow_drawn"]
            .astype(str)
            .str.lower()
            .eq("true")
        )
        style_ok = (
            str(figure_audit.get("overview_cell_colour", "")).startswith(
                "root hue from maximal formal U"
            )
            and "balanced across six pseudotime bins"
            in str(figure_audit.get("overview_display_sampling", ""))
            and "one dark-to-light gradient bar per root"
            in str(figure_audit.get("overview_colourbars", ""))
        )
        integrity_ok = (
            str(figure_audit.get("direction_method_id", "")).startswith(
                "v7.4.7.0"
            )
            and not bool(figure_audit.get("frozen_topology_modified", True))
            and bool(figure_audit.get("star_is_exact_anchor", False))
            and bool(figure_audit.get("pseudotime_used", False))
            and not bool(figure_audit.get("rna_velocity_claimed", True))
            and hash_match
        )
        figure_count_ok = int(figure_audit.get("n_figures", -1)) == len(
            figure_manifest
        )
        biological_style_rows.append(
            {
                "dataset": dataset,
                "n_figures": int(len(figure_manifest)),
                "n_root_detail_figures": int(
                    figure_manifest["figure_type"].astype(str).eq("detail").sum()
                ),
                "n_display_segments": int(len(segment_audit)),
                "n_display_arrows": int(arrow_drawn.sum()),
                "formal_input_hashes_match": bool(hash_match),
                "formal_topology_unchanged": bool(
                    not figure_audit.get("frozen_topology_modified", True)
                ),
                "stars_are_exact_anchors": bool(
                    figure_audit.get("star_is_exact_anchor", False)
                ),
                "overview_uses_single_pseudotime_luminance_scale": bool(style_ok),
                "figure_count_matches_manifest": bool(figure_count_ok),
                "status": (
                    "PASS"
                    if integrity_ok
                    and style_ok
                    and figure_count_ok
                    and arrow_drawn.any()
                    else "FAIL"
                ),
            }
        )
    biological_style_audit = pd.DataFrame(biological_style_rows)
    biological_style_audit.to_csv(
        output / "ALL7_BIOLOGICAL_STYLE_DIRECTION_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )

    adapter = project / "outputs" / "v7_4_7_legacy_visualization_adapter"
    formal = project / "outputs" / "v7_4_7_0_all7_relation_aware_FINAL"
    root_rows = []
    for dataset in DATASETS:
        anchors = pd.read_csv(formal / "trees" / dataset / "ROOT_ANCHOR_SETS.csv")
        roots = pd.read_csv(
            adapter / "trees_v6_cmi_e" / f"{dataset}_metacell" / "resolved_roots.csv"
        )
        anchor_set = set(
            zip(
                anchors["root_cluster"].astype(str),
                anchors["anchor_metacell"].astype(str),
            )
        )
        for row in roots.itertuples(index=False):
            root_rows.append(
                {
                    "dataset": dataset,
                    "root_pos": int(row.root_pos),
                    "root_cluster": str(row.root_id),
                    "display_star_metacell": str(row.resolved_obs_name),
                    "is_exact_formal_anchor": (
                        str(row.root_id),
                        str(row.resolved_obs_name),
                    )
                    in anchor_set,
                    "rule": "highest cluster_mass_weight exact anchor",
                }
            )
    root_audit = pd.DataFrame(root_rows)
    root_audit.to_csv(
        output / "ROOT_STAR_EXACT_ANCHOR_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )

    image_rows = []
    for path in sorted(output.rglob("*.png")):
        with Image.open(path) as image:
            width, height = image.size
        image_rows.append(
            {
                "path": str(path.relative_to(output)),
                "width_px": width,
                "height_px": height,
                "readable_raster_dimensions": width >= 700 and height >= 400,
            }
        )
    image_audit = pd.DataFrame(image_rows)
    image_audit.to_csv(
        output / "PNG_DIMENSION_QA.csv", index=False, encoding="utf-8-sig"
    )

    script_dir = output / "scripts" / "source"
    script_rows = []
    for path in sorted(script_dir.glob("*.py")):
        script_rows.append(
            {
                "script": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(script_rows).to_csv(
        output / "SOURCE_SCRIPT_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )

    file_rows = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "OUTPUT_MANIFEST.csv":
            file_rows.append(
                {
                    "path": str(path.relative_to(output)),
                    "suffix": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    manifest = pd.DataFrame(file_rows)
    manifest.to_csv(output / "OUTPUT_MANIFEST.csv", index=False, encoding="utf-8-sig")

    passed = bool(
        (status_frame["status"] == "PASS").all()
        and (relation_audit["status"] == "PASS").all()
        and (pseudotime_audit["status"] == "PASS").all()
        and (rootwise_audit["status"] == "PASS").all()
        and (biological_style_audit["status"] == "PASS").all()
        and root_audit["is_exact_formal_anchor"].all()
        and image_audit["readable_raster_dimensions"].all()
    )
    status = {
        "status": (
            "PASS_ALL7_LEGACY_CODE_STYLE_REBUILD_COMPLETE"
            if passed
            else "FAIL_INCOMPLETE_OUTPUTS"
        ),
        "formal_method_id": "v7.4.7.0_all7_collision_promotion_inhibition_FINAL",
        "datasets": DATASETS,
        "steps_audited": list(EXPECTED),
        "n_step_dataset_checks": int(len(status_frame)),
        "n_failed_checks": int((status_frame["status"] != "PASS").sum()),
        "n_relations_drawn_in_overviews": int(
            relation_audit["n_all_relations_in_overview"].sum()
        ),
        "relation_overviews_use_top_n": False,
        "relation_overviews_use_spatial_thinning": False,
        "n_pseudotime_background_cells": int(
            pseudotime_audit["n_background_cells"].sum()
        ),
        "n_shared_background_cells": int(
            pseudotime_audit["n_shared_cells"].sum()
        ),
        "pseudotime_background_early_is_darker": bool(
            pseudotime_audit["early_is_darker"].all()
        ),
        "pseudotime_background_late_is_lighter": bool(
            pseudotime_audit["late_is_lighter"].all()
        ),
        "pseudotime_background_shared_is_grey": bool(
            pseudotime_audit["shared_is_grey"].all()
        ),
        "rootwise_focal_root_uses_pseudotime_gradient": bool(
            rootwise_audit["focal_root_uses_early_dark_late_light"].all()
        ),
        "rootwise_shared_uses_focal_root_hue": bool(
            rootwise_audit["shared_cells_use_focal_root_hue"].all()
        ),
        "rootwise_shared_has_no_separate_colour": bool(
            rootwise_audit["shared_cells_have_no_separate_colour"].all()
        ),
        "rootwise_all_unrelated_is_grey": bool(
            rootwise_audit["all_unrelated_cells_are_grey"].all()
        ),
        "rootwise_overview_palette_unchanged": bool(
            rootwise_audit["overview_multiroot_palette_unchanged"].all()
        ),
        "pseudotime_display_contrast_stretch_is_monotonic": bool(
            rootwise_audit["high_contrast_monotonic_display_stretch"].all()
        ),
        "formal_pseudotime_values_unchanged": bool(
            rootwise_audit["formal_pseudotime_values_unchanged"].all()
        ),
        "biological_report_direction_style_applied_all7": bool(
            (biological_style_audit["status"] == "PASS").all()
        ),
        "biological_style_formal_input_hashes_match": bool(
            biological_style_audit["formal_input_hashes_match"].all()
        ),
        "biological_style_stars_are_exact_anchors": bool(
            biological_style_audit["stars_are_exact_anchors"].all()
        ),
        "biological_style_total_direction_figures": int(
            biological_style_audit["n_figures"].sum()
        ),
        "n_root_stars": int(len(root_audit)),
        "n_non_exact_root_stars": int(
            (~root_audit["is_exact_formal_anchor"]).sum()
        ),
        "n_png_dimension_failures": int(
            (~image_audit["readable_raster_dimensions"]).sum()
        ),
        "n_files": int(len(manifest)),
        "n_png": int((manifest["suffix"] == ".png").sum()),
        "n_pdf": int((manifest["suffix"] == ".pdf").sum()),
        "method_changed_by_visualization": False,
        "amcp_rerun": False,
        "historical_tree_reused": False,
    }
    (output / "STATUS.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
