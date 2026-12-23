
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT
# ============================================================

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
DATASET = "xenium_breast"


# ============================================================
# Helpers
# ============================================================

def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")

    mod = importlib.util.module_from_spec(spec)

    # IMPORTANT:
    # dataclasses and several stdlib features expect the module
    # to already exist in sys.modules while its code executes.
    sys.modules[name] = mod

    try:
        spec.loader.exec_module(mod)
    except Exception:
        # Do not leave a half-imported broken module behind.
        sys.modules.pop(name, None)
        raise

    return mod


def first_existing(paths):
    for p in paths:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "None of these files exists:\n"
        + "\n".join(str(x) for x in paths)
    )


def find_soft_script():
    found = [
        p
        for p in PROJECT.rglob("make_soft_assignment_visualization*.py")
        if (
            "backup" not in p.name.lower()
            and "__pycache__" not in str(p).lower()
        )
    ]

    if not found:
        raise FileNotFoundError(
            "Cannot find make_soft_assignment_visualization*.py "
            "anywhere under project root."
        )

    # Prefer the publication/lowercase v3 renderer.
    found.sort(
        key=lambda p: (
            "lowercase" not in p.name.lower(),
            "v3" not in p.name.lower(),
            p.name != "make_soft_assignment_visualization.py",
            len(str(p)),
        )
    )

    print("[SOFT SEARCH RESULTS]")
    for x in found[:8]:
        print("   ", x)

    print("[SOFT SELECTED]", found[0])

    return found[0]


def copy_projection(projection):
    out = {}
    for k, v in projection.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


# ============================================================
# Locate exact authority scripts
# ============================================================

candidate_matches = [
    p
    for p in PROJECT.rglob(
        "make_final_candidate_graph_publish_style_v15_nicheforest_v15_lowercase_nofooter_fixed.py"
    )
    if (
        "backup" not in p.name.lower()
        and "__pycache__" not in str(p).lower()
    )
]

if not candidate_matches:
    raise FileNotFoundError(
        "Cannot find the accepted candidate renderer anywhere under project root."
    )

candidate_matches.sort(
    key=lambda p: (
        "legacy_v7_4_7_exact_rebuild" not in str(p).lower(),
        len(str(p)),
    )
)

candidate_script = candidate_matches[0]

print("[CANDIDATE SEARCH RESULTS]")
for x in candidate_matches[:8]:
    print("   ", x)

print("[CANDIDATE SELECTED]", candidate_script)

comparison_script = first_existing([
    HERE / "make_candidate_to_previous_final_display_comparison_v2.py",
])

relation_wrapper = first_existing([
    HERE / "visualize_v7_8_1_frozen_relations_legacy_v12.py",
])

soft_script = find_soft_script()

print("[PROJECT]", PROJECT)
print("[CANDIDATE]", candidate_script)
print("[COMPARE]", comparison_script)
print("[SOFT]", soft_script)
print("[RELATION]", relation_wrapper)


# ============================================================
# 1. Recover the EXACT A/D frozen trajectory-aware UMAP
#
# Do not independently calculate a new UMAP.
# Reuse the exact accepted candidate renderer coordinate adapter.
# ============================================================

cand = load_module(
    candidate_script,
    "nf_candidate_same_umap_authority",
)

cmp = load_module(
    comparison_script,
    "nf_candidate_final_compare_same_umap",
)

(
    data,
    AUTH_PROJECTION,
    AUTH_META,
    auth_spatial,
    auth_colors,
    auth_label,
) = cmp.prepare_accepted_coordinates(
    PROJECT,
    DATASET,
    cand,
)

AUTH_META = np.asarray(
    AUTH_META,
    dtype=float,
)

print()
print("========== COORDINATE AUTHORITY ==========")
print("[LABEL]", auth_label)
print("[RAW CELLS]", len(AUTH_PROJECTION["coords"]))
print("[METACELLS]", AUTH_META.shape)
print("[SOURCE]", AUTH_PROJECTION.get("source", "unknown"))
print("[NOTE]", AUTH_PROJECTION.get("note", ""))
print("==========================================")

if AUTH_META.ndim != 2 or AUTH_META.shape[1] != 2:
    raise RuntimeError(
        f"Invalid AUTH_META shape: {AUTH_META.shape}"
    )

if not np.isfinite(AUTH_META).any():
    raise RuntimeError(
        "Authoritative metacell UMAP contains no finite coordinates."
    )

for required in ["coords", "labels"]:
    if required not in AUTH_PROJECTION:
        raise RuntimeError(
            f"Authoritative projection missing '{required}'"
        )


# ============================================================
# 2. REDRAW B ? Soft root assignment
#
# Same A matrix / roots / diagnostics.
# Only replace UMAP projection and metacell coordinates.
# ============================================================

soft = load_module(
    soft_script,
    "nf_soft_same_frozen_umap",
)

soft_original_loader = soft.load_umap_background_and_meta


def soft_same_umap_loader(
    project_root,
    dataset,
    cluster_labels,
    cluster_mod,
    dense_root_arg,
):
    if str(dataset) != DATASET:
        return soft_original_loader(
            project_root,
            dataset,
            cluster_labels,
            cluster_mod,
            dense_root_arg,
        )

    projection = copy_projection(
        AUTH_PROJECTION
    )

    # Soft renderer later attaches its own palette;
    # geometry remains exactly the A/D geometry.
    print(
        "[B SAME-UMAP] using accepted frozen trajectory-aware "
        "projection from candidate renderer",
        flush=True,
    )

    return (
        projection,
        AUTH_META.copy(),
    )


soft.load_umap_background_and_meta = soft_same_umap_loader


soft_out = (
    PROJECT
    / "outputs"
    / "CB_figure"
    / "soft_assignment_v3_frozen_trajectory_umap"
)

# This is our new generated output only; safe to rebuild.
if soft_out.exists():
    shutil.rmtree(soft_out)

final_root = (
    PROJECT
    / "outputs"
    / "v7_8_1_frozen_visualization_adapter_final_embedding"
)

old_argv = sys.argv[:]

try:
    sys.argv = [
        str(soft_script),
        "--project-root",
        str(PROJECT),
        "--final-root",
        str(final_root),
        "--datasets",
        DATASET,
        "--out-root",
        str(soft_out),
        "--overview-only",
        "--dpi",
        "300",
    ]

    print()
    print("========== REBUILD FIGURE 2B ==========")

    rc = soft.main()

    if rc not in (None, 0):
        raise RuntimeError(
            f"Soft assignment renderer returned {rc}"
        )

finally:
    sys.argv = old_argv


soft_png = (
    soft_out
    / DATASET
    / "soft_assignment_overview_v3.png"
)

if not soft_png.is_file():
    raise FileNotFoundError(
        f"Missing rebuilt B:\n{soft_png}"
    )

print("[PASS B]", soft_png)


# ============================================================
# 3. REDRAW C ? Cross-trajectory relations
#
# Keep:
#   frozen supported relation table
#   branch priors
#   frozen A0 graph
#   representative skeleton
#
# Replace ONLY legacy.setup_cluster_projection().
# ============================================================

rel = load_module(
    relation_wrapper,
    "nf_relation_same_frozen_umap",
)

def patched_load_legacy(path):
    # Import the legacy renderer using the SAFE importer above.
    # Do NOT call rel.load_legacy(), because its internal import
    # does not register the module in sys.modules before execution.
    legacy = load_module(
        Path(path),
        "legacy_interaction_v12_same_frozen_umap",
    )

    # Preserve the frozen wrapper's accepted relation terminology.
    if hasattr(legacy, "EVENT_LABELS"):
        legacy.EVENT_LABELS.update(
            {
                "collision": "collision-like spatial convergence",
                "promotion": "promotion-like branch response",
                "inhibition": "inhibition-like association",
            }
        )

    original_setup = legacy.setup_cluster_projection

    def same_umap_setup(
        project_root,
        final_root_arg,
        dataset,
        args,
    ):
        if str(dataset) != DATASET:
            return original_setup(
                project_root,
                final_root_arg,
                dataset,
                args,
            )

        projection = copy_projection(
            AUTH_PROJECTION
        )

        if "meta_index" not in projection:
            raise RuntimeError(
                "Authoritative candidate projection does not contain "
                "'meta_index'. Stop rather than mixing coordinate systems."
            )

        print(
            "[C SAME-UMAP] relation renderer uses the exact "
            "accepted frozen trajectory-aware projection",
            flush=True,
        )

        return (
            projection,
            AUTH_META.copy(),
            pd.DataFrame(
                index=np.arange(
                    AUTH_META.shape[0]
                )
            ),
        )

    legacy.setup_cluster_projection = same_umap_setup

    return legacy


rel.load_legacy = patched_load_legacy

# Only rebuild the breast figure, not all seven datasets.
rel.DATASETS = [
    DATASET
]


relation_out = (
    PROJECT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "04_tree_tree_interaction_v12_refined_same_frozen_umap"
)

if relation_out.exists():
    shutil.rmtree(relation_out)


release = (
    PROJECT
    / "outputs"
    / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
)

direction_root = (
    PROJECT
    / "outputs"
    / "v7_8_1_frozen_direction"
)

direction_fig_root = (
    PROJECT
    / "outputs"
    / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
    / "06_final_exact_anchor_direction_v3"
)


old_argv = sys.argv[:]

try:
    sys.argv = [
        str(relation_wrapper),
        "--project-root",
        str(PROJECT),
        "--release",
        str(release),
        "--adapter",
        str(final_root),
        "--direction-root",
        str(direction_root),
        "--direction-figure-root",
        str(direction_fig_root),
        "--output-dir",
        str(relation_out),
        "--dpi",
        "300",
    ]

    print()
    print("========== REBUILD FIGURE 2C ==========")

    rc = rel.main()

    if rc not in (None, 0):
        raise RuntimeError(
            f"Relation renderer returned {rc}"
        )

finally:
    sys.argv = old_argv


relation_png = (
    relation_out
    / DATASET
    / "tree_tree_interaction_event_overview_v12.png"
)

if not relation_png.is_file():
    raise FileNotFoundError(
        f"Missing rebuilt C:\n{relation_png}"
    )

print("[PASS C]", relation_png)


# ============================================================
# 4. Patch main Figure 2 assembler
# ============================================================

assembler = (
    HERE
    / "assemble_revised_main_figures_v1.py"
)

if not assembler.is_file():
    raise FileNotFoundError(
        assembler
    )

text = assembler.read_text(
    encoding="utf-8"
)

backup = assembler.with_name(
    assembler.stem
    + "_backup_before_same_umap_BC.py"
)

if not backup.exists():
    shutil.copy2(
        assembler,
        backup,
    )
    print("[BACKUP ASSEMBLER]", backup)


# B
text = text.replace(
    '"soft_assignment_v3_lowercase"',
    '"soft_assignment_v3_frozen_trajectory_umap"',
)

# C folder name
text = text.replace(
    '"04_tree_tree_interaction_v12_refined"',
    '"04_tree_tree_interaction_v12_refined_same_frozen_umap"',
)

# C parent:
# old C is in FROZEN_legacy_style_rebuild,
# new C is in trajectory_embedding_connected_rebuild.
old_relation_parent = (
    '/ "CB_figure_v7_8_1_FROZEN_legacy_style_rebuild"\n'
    '    / "04_tree_tree_interaction_v12_refined_same_frozen_umap"'
)

new_relation_parent = (
    '/ "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"\n'
    '    / "04_tree_tree_interaction_v12_refined_same_frozen_umap"'
)

if old_relation_parent in text:
    text = text.replace(
        old_relation_parent,
        new_relation_parent,
        1,
    )


required = [
    "soft_assignment_v3_frozen_trajectory_umap",
    "04_tree_tree_interaction_v12_refined_same_frozen_umap",
]

missing = [
    x
    for x in required
    if x not in text
]

if missing:
    raise RuntimeError(
        "Assembler patch audit failed: "
        + repr(missing)
    )

compile(
    text,
    str(assembler),
    "exec",
)

assembler.write_text(
    text,
    encoding="utf-8",
)

print("[PASS] assembler updated")


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("==============================================")
print("[FINAL] FIGURE 2 B/C SAME-UMAP REBUILD PASS")
print("[B]", soft_png)
print("[C]", relation_png)
print("[AUTHORITY]", AUTH_PROJECTION.get("source", "candidate renderer"))
print("==============================================")
