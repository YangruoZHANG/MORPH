#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Context-aware, state-concordant exact CellMarker detailed-label annotation v6.3 for CASCAT metacells.

Why v6.3 exists
---------------
v6 proved that exact ``cell_name`` values from Cell_marker_Human*.xlsx can be
attached to CASCAT metacells, but it could still force an exact database label
when every candidate was biologically incompatible or weakly supported. That
created over-specific labels such as tissue-specific cells supported by only two
shared markers.

v6.3 keeps exact CellMarker labels only when they pass evidence gates. Otherwise
it falls back to the existing v5 TME detailed label instead of inventing false
precision.

Inputs
------
data/标签/trajectory_marker_table_annotation_v3/<dataset>/
    <dataset>_node_marker_annotation_v3.csv
    <dataset>_node_marker_top_labels_long_v3.csv

data/标签/trajectory_marker_table_annotation_v5/<dataset>/
    <dataset>_node_marker_annotation_v5.csv

Outputs
-------
data/标签/trajectory_marker_cellmarker_detailed/<dataset>/
    <dataset>_node_cellmarker_detailed_annotation_v6_3.csv
    <dataset>_node_cellmarker_candidate_audit_long_v6_3.csv
    <dataset>_cellmarker_detailed_annotation_qc_v6_3.csv

PowerShell example
------------------
python algorithm\标签\trajectory_marker_cellmarker_detailed.py `
  --project-root "D:\\桌面\\BASE_CASCAT" `
  --datasets GSE245582

Important
---------
The script can only select among candidates present in the v3 long table. If v3
was generated with ``--top-k 8``, v6.3 sees only eight candidates per node. For
maximum detailed-label coverage, rerun v3 with ``--top-k 30`` before v6.3.

v6.3 keeps the v6.2 context-aware and state-concordant framework and adds
five final safeguards:
  1) Innate lymphoid cells (ILCs) are explicitly classified as lymphoid/T-NK-like.
  2) Airway/bronchial smooth-muscle labels require lung context.
  3) Marginal-/CSF-associated macrophage labels require CNS/CSF context.
  4) Naive-T states are explicitly checked against cytotoxic T/NK states.
  5) Tissue-resident-memory T (TRM) labels require canonical retention markers.

v6.3 also preserves every audit field so exact-label overrides and rejections remain
fully traceable.

v6.3 adds three safeguards on top of v6.1:
  1) explicit dataset-context overrides for accession-only dataset names (including
     GSE245582 -> melanoma/skin/PDX/tumor/BRAF context);
  2) cancer-context compatibility checks that reject cancer-state labels borrowed
     from an unrelated cancer context;
  3) within-major state-concordance checks, so a candidate such as central-memory T
     cannot silently replace a cytotoxic-T annotation unless marker evidence is
     strong enough to support that state override.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Major lineage marker sets. These are guardrails, not a replacement database.
# -----------------------------------------------------------------------------
MAJOR_GENE_SETS: dict[str, set[str]] = {
    "T/NK-like": {
        "PTPRC", "CD2", "CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2",
        "CD4", "CD8A", "CD8B", "IL7R", "CCR7", "SELL", "LTB", "NKG7", "GNLY",
        "GZMB", "GZMK", "GZMA", "PRF1", "KLRD1", "KLRB1", "FOXP3", "IL2RA",
        "CTLA4", "TIGIT", "LAG3", "PDCD1", "HAVCR2", "CCL5",
    },
    "B/plasma-like": {
        "MS4A1", "CD79A", "CD79B", "BANK1", "CD74", "HLA-DRA", "MZB1", "JCHAIN",
        "SDC1", "XBP1", "IGHG1", "IGHM", "IGKC", "IGLC1", "IGLC2", "IGLC3", "IGHA1",
    },
    "Macrophage/monocyte-like": {
        "PTPRC", "LYZ", "LST1", "AIF1", "TYROBP", "FCER1G", "C1QA", "C1QB", "C1QC",
        "CSF1R", "MARCO", "MRC1", "CD68", "CD163", "MSR1", "APOE", "TREM2",
        "IL1B", "TNF", "CXCL2", "CXCL10", "FCGR3A", "FCGR1A",
    },
    "Dendritic-like": {
        "PTPRC", "CLEC10A", "ITGAX", "FCER1A", "CD1C", "LAMP3", "CCR7", "CD83",
        "CLEC9A", "XCR1", "IRF8", "BATF3", "FLT3", "HLA-DRA", "HLA-DPB1",
    },
    "Granulocyte/neutrophil-like": {
        "S100A8", "S100A9", "LTF", "CAMP", "MPO", "ELANE", "CSF3R", "FCGR3B",
        "CXCR2", "RETNLG", "MMP8", "MMP9", "LCN2",
    },
    "Mast-like": {"TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC", "GATA2"},
    "Endothelial-like": {
        "PECAM1", "VWF", "KDR", "FLT1", "CLDN5", "RAMP2", "ENG", "EMCN", "ACKR1",
        "LYVE1", "PROX1", "PDPN", "ESAM", "PLVAP", "SELP", "FLT4", "CCL21", "MMRN1",
    },
    "Fibroblast/CAF-like": {
        "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL6A1", "DCN", "LUM", "FAP",
        "PDGFRA", "PDGFRB", "FN1", "THY1", "CXCL12", "MMP2", "MMP11", "AEBP1",
        "POSTN", "SPARC", "DPT", "FMOD", "PRELP", "PRG4", "TNC",
    },
    "Pericyte/smooth muscle-like": {
        "ACTA2", "TAGLN", "MYH11", "RGS5", "MCAM", "CSPG4", "DES", "NOTCH3",
        "PDGFRB", "MYL9", "TPM2", "CNN1",
    },
    "Tumor/epithelial-like": {
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT14", "KRT5", "KRT15", "KRT17",
        "MUC1", "PROM1", "ALDH1A1", "MET", "SOX2", "CD24", "TACSTD2", "CLDN4", "CLDN7",
        "COL17A1",
    },
    "Proliferative-like": {
        "MKI67", "TOP2A", "UBE2C", "STMN1", "BIRC5", "PCNA", "HMGB2", "CENPF",
        "TYMS", "MCM2", "MCM5", "MCM6", "AURKB", "CENPE",
    },
}

PROLIFERATION_GENES = MAJOR_GENE_SETS["Proliferative-like"]
STEM_PROGENITOR_GENES = {
    "PROM1", "ALDH1A1", "SOX2", "KRT5", "KRT14", "KRT15", "KRT17", "COL17A1",
    "TP63", "NGFR", "ITGA6", "CD44", "LGR5",
}
TREG_GENES = {"FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2"}
CYTOTOXIC_GENES = {"CD8A", "CD8B", "NKG7", "GNLY", "GZMB", "GZMK", "GZMA", "PRF1", "CCL5"}
MEMORY_T_GENES = {"CCR7", "IL7R", "SELL", "TCF7", "LEF1", "MAL", "LTB"}
NAIVE_T_GENES = {"CCR7", "IL7R", "SELL", "TCF7", "LEF1", "MAL", "LTB", "MALAT1"}
ILC_GENES = {
    "ID2", "IL7R", "KLRB1", "KIT", "AREG", "RORA", "RORC", "GATA3",
    "NCR1", "KLRD1", "XCL1", "XCL2", "IL1RL1", "IL23R",
}
# A TRM call must contain at least one canonical tissue-retention marker and at
# least two markers from the broader TRM-support set. This prevents a mixed
# CCL5/CCR7/IL7R signature from being overcalled as TRM.
TRM_CORE_GENES = {"CD69", "ITGAE", "CXCR6", "ZNF683", "RUNX3", "CD101"}
TRM_SUPPORT_GENES = TRM_CORE_GENES | {"RGS1", "ITGB1", "ITGB2", "CCL5", "XCL1", "XCL2"}
LYMPHATIC_ENDOTHELIAL_GENES = {"LYVE1", "PROX1", "PDPN", "FLT4", "CCL21", "MMRN1", "PECAM1"}
INFLAMMATORY_MYELOID_GENES = {"IL1B", "TNF", "CXCL2", "CXCL10", "S100A8", "S100A9"}
CONTRACTILE_GENES = {"ACTA2", "TAGLN", "MYH11", "CNN1", "MYL9", "TPM2"}
CAF_GENES = {"FAP", "POSTN", "MMP11", "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "CXCL12"}
PLASMA_GENES = {"MZB1", "JCHAIN", "SDC1", "XBP1", "IGHG1", "IGHA1", "IGKC", "IGLC1", "IGLC2", "IGLC3"}

# Explicit context for accession-only dataset names. Keep this conservative: only
# add entries when the dataset identity is known. Users can still extend context
# at runtime with --context-keywords.
DATASET_CONTEXT_OVERRIDES: dict[str, set[str]] = {
    "gse245582": {"melanoma", "skin", "pdx", "tumor", "braf", "braf-mutant"},
    "xenium_melanoma": {"melanoma", "skin", "tumor"},
    "xenium_breast": {"breast", "mammary", "tumor"},
    "xenium_lung": {"lung", "pulmonary", "tumor"},
    "xenium_pancreatic": {"pancreas", "pancreatic", "tumor"},
}

# Cancer-context families are used only to block exact cancer-state names that
# originate from an unrelated malignant context. Broad normal-lineage labels such
# as Vascular cell or Fibroblast-like cell are not rejected merely because their
# database record came from another normal tissue.
CANCER_CONTEXT_FAMILY_PATTERNS: dict[str, tuple[str, ...]] = {
    "melanoma": (r"melanoma", r"melanocytic"),
    "breast": (r"breast", r"mammary"),
    "pancreatic": (r"pancrea", r"pdac"),
    "lung": (r"lung", r"pulmonary", r"nsclc", r"sclc"),
    "colorectal": (r"colorectal", r"colon", r"rectal"),
    "gastric": (r"gastric", r"stomach"),
    "liver": (r"liver", r"hepatic", r"hepatocellular", r"hcc"),
    "ovarian": (r"ovary", r"ovarian"),
    "prostate": (r"prostate",),
    "renal": (r"renal", r"kidney"),
    "urothelial": (r"urothel", r"bladder"),
    "brain": (r"glioma", r"glioblast", r"brain"),
    "leukemia": (r"leukemia", r"leukaemia"),
    "lymphoma": (r"lymphoma", r"hodgkin"),
}

STATE_MARKER_SETS: dict[str, set[str]] = {
    "cytotoxic_t": CYTOTOXIC_GENES,
    "memory_t": MEMORY_T_GENES,
    "naive_t": NAIVE_T_GENES,
    "regulatory_t": TREG_GENES,
    "proliferative": PROLIFERATION_GENES,
    "stem_progenitor": STEM_PROGENITOR_GENES,
    "basal_epithelial": {"KRT5", "KRT14", "KRT17", "TP63", "S100A2"},
    "lymphatic_endothelial": LYMPHATIC_ENDOTHELIAL_GENES,
    "inflammatory_myeloid": INFLAMMATORY_MYELOID_GENES,
    "m2_macrophage": {"MRC1", "CD163", "MSR1", "APOE", "TREM2", "ARG1"},
}

# These pairs are treated as potentially conflicting states within the same
# lineage. A candidate can override the v5 state only with stronger marker
# evidence (>=2 candidate-state hits and zero support for the conflicting v5 state).
MUTUALLY_CONFLICTING_STATE_PAIRS = {
    frozenset({"cytotoxic_t", "memory_t"}),
    frozenset({"cytotoxic_t", "naive_t"}),
    frozenset({"cytotoxic_t", "regulatory_t"}),
    frozenset({"inflammatory_myeloid", "m2_macrophage"}),
}


# Labels that name an anatomical compartment or disease-specific state rather
# than a broadly transferable cell identity. They require matching dataset
# context, otherwise they are rejected as exact display labels.
CONTEXT_SPECIFIC_RULES: list[tuple[str, set[str], str]] = [
    (r"alveolar|aerocyte|airway|bronchial", {"lung", "pulmonary"}, "lung_specific"),
    (r"theca|ovarian|ovary", {"ovary", "ovarian"}, "ovary_specific"),
    (r"hepatic|hepatocyte|bile duct|cholangiocyte", {"liver", "hepatic"}, "liver_specific"),
    (r"dental|odont|tooth", {"dental", "tooth"}, "dental_specific"),
    (r"esophageal", {"esophagus", "esophageal"}, "esophagus_specific"),
    (r"limbal|cornea|photoreceptor|retina", {"eye", "cornea", "retina", "ocular"}, "eye_specific"),
    (r"renal|kidney|vasa recta", {"kidney", "renal"}, "kidney_specific"),
    (r"neural crest|melanocyte|melanocytic", {"melanoma", "skin", "neural"}, "neural_crest_or_melanocytic_specific"),
    (r"astrocyte|glial|neuron|leptomeningeal", {"brain", "neural", "cns"}, "central_nervous_system_specific"),
    (
        r"marginal[- ]associated macrophage|csf[- ]associated macrophage|cerebrospinal.*macrophage",
        {"brain", "neural", "cns", "csf", "cerebrospinal fluid"},
        "cns_or_csf_macrophage_specific",
    ),
    (r"myotube|skeletal muscle|muscularis", {"muscle", "myogenic"}, "muscle_specific"),
    (r"lymph node cell|tonsil cell", {"lymph node", "tonsil", "lymphoid"}, "anatomical_compartment_label"),
    (r"hodgkin|reed.?sternberg", {"hodgkin", "lymphoma"}, "hodgkin_specific"),
    (r"leukemia", {"leukemia", "leukaemia"}, "leukemia_specific"),
    (r"pelvic epithelial", {"pelvis", "urothelial", "urinary"}, "pelvic_specific"),
    (r"tendon cell", {"tendon", "tenocyte"}, "tendon_specific"),
    (r"chondro|cartilage|fibrochondro", {"cartilage", "chondrocyte"}, "cartilage_specific"),
]

# Strongly off-context label words even when no dataset context is known.
HARD_LABEL_PATTERNS = [
    r"blastomere", r"\b1-cell\b", r"\b2-cell\b", r"\b4-cell\b", r"\b8-cell\b",
    r"embryo", r"fetal germ", r"oocyte", r"spermat", r"trophoblast",
]


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def parse_datasets(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        for token in str(value).split(","):
            token = token.strip()
            if token and token not in out:
                out.append(token)
    return out


def parse_int(x: Any) -> int | None:
    if pd.isna(x):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)) and np.isfinite(x):
        return int(x)
    s = str(x).strip()
    if not s:
        return None
    if re.fullmatch(r"-?\d+(\.0+)?", s):
        return int(float(s))
    m = re.search(r"(-?\d+)$", s)
    return int(m.group(1)) if m else None


def num(x: Any, default: float = 0.0) -> float:
    try:
        y = float(pd.to_numeric(x, errors="coerce"))
        return y if np.isfinite(y) else default
    except Exception:
        return default


def split_symbols(value: Any) -> set[str]:
    if pd.isna(value):
        return set()
    out: set[str] = set()
    for token in re.split(r"[;,/|]+", str(value)):
        token = token.strip().upper()
        if token and token not in {"NAN", "NONE", "NULL", "NA"}:
            out.add(token)
    return out


def has_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, flags=re.I) for p in patterns)


def mode_clean(values: pd.Series) -> str:
    vals = [str(x).strip() for x in values.dropna().tolist()]
    vals = [x for x in vals if x and x.lower() not in {"nan", "none", "null"}]
    return Counter(vals).most_common(1)[0][0] if vals else ""


def locate_marker_table(project_root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        p = explicit if explicit.is_absolute() else project_root / explicit
        if not p.is_file():
            raise FileNotFoundError(f"Marker table not found: {p}")
        return p

    data_dir = project_root / "data"
    hits = sorted(data_dir.glob("Cell_marker_Human*.xlsx"))
    if not hits:
        hits = sorted(data_dir.glob("*marker*Human*.xlsx"))
    if not hits:
        raise FileNotFoundError(
            f"No Cell_marker_Human*.xlsx found under {data_dir}. Pass --marker-table explicitly."
        )
    return hits[0]


def normalize_major(major: Any) -> str:
    s = str(major).strip()
    aliases = {
        "T/NK": "T/NK-like",
        "B/plasma": "B/plasma-like",
        "Macrophage": "Macrophage/monocyte-like",
        "Endothelial": "Endothelial-like",
        "CAF": "Fibroblast/CAF-like",
        "Tumor/epi": "Tumor/epithelial-like",
        "Granulocyte": "Granulocyte/neutrophil-like",
    }
    return aliases.get(s, s)


def infer_context_keywords(dataset: str, explicit: str = "") -> set[str]:
    tokens: set[str] = set()
    low = dataset.lower()

    # Accession-only datasets cannot reveal tissue context from their name, so use
    # explicit, auditable overrides where available.
    tokens |= DATASET_CONTEXT_OVERRIDES.get(low, set())

    automatic = {
        "breast": {"breast", "mammary"},
        "lung": {"lung", "pulmonary"},
        "melanoma": {"melanoma", "skin"},
        "pancreatic": {"pancreas", "pancreatic"},
        "pancreas": {"pancreas", "pancreatic"},
    }
    for key, vals in automatic.items():
        if key in low:
            tokens |= vals
    for x in str(explicit).split(","):
        x = x.strip().lower()
        if x:
            tokens.add(x)
    return tokens


def classify_candidate_major(label: str, cell_type: str = "") -> str | None:
    """Classify lineage from cell identity fields only.

    Tissue/cancer metadata are intentionally excluded. In v6, a candidate could
    become 'Tumor/epithelial-like' merely because its cancer_type contained the
    word 'cancer'; the v6.1+ lineage classifier removes that leakage.
    """
    s = f"{label} {cell_type}".lower()
    if re.search(r"innate lymphoid|\bilc(?:1|2|3)?\b", s):
        return "T/NK-like"
    if re.search(r"t[- ]?cell|cd4|cd8|treg|regulatory.*t|cytotoxic|\bnk\b|nkt|natural killer|t helper", s):
        return "T/NK-like"
    if re.search(r"b[- ]?cell|plasma|plasmablast", s):
        return "B/plasma-like"
    if re.search(r"macrophage|monocyte|kupffer|microglia|myeloid|mono-macrophage|\btam\b", s):
        return "Macrophage/monocyte-like"
    if re.search(r"dendritic|\bdc\b|c?dc1|c?dc2", s):
        return "Dendritic-like"
    if re.search(r"granulocyte|neutrophil|pro-neutrophil|ltf", s):
        return "Granulocyte/neutrophil-like"
    if re.search(r"mast", s):
        return "Mast-like"
    if re.search(r"endothelial|aerocyte|vascular|capillar|sinusoidal|lymphatic", s):
        return "Endothelial-like"
    if re.search(r"pericyte|smooth muscle|mural", s):
        return "Pericyte/smooth muscle-like"
    if re.search(r"fibroblast|\bcaf\b|cancer.associated fibroblast|stromal|matrix fibroblast", s):
        return "Fibroblast/CAF-like"
    if re.search(r"proliferat|cycling|cell cycle|mitotic", s):
        return "Proliferative-like"
    if re.search(
        r"epithelial|epithelium|tumou?r|carcinoma|malignant|adenocarcinoma|luminal|myo-epithelial|"
        r"basal[- ]?(?:like|progenitor|epithelial)|keratinocyte|cancer stem",
        s,
    ):
        return "Tumor/epithelial-like"
    return None


def best_gene_major(genes: set[str]) -> tuple[str, int]:
    votes = [(major, len(genes & marker_set)) for major, marker_set in MAJOR_GENE_SETS.items()]
    if not votes:
        return "Unclassified", 0
    votes.sort(key=lambda x: (-x[1], x[0]))
    return votes[0]


def context_specificity(label: str, context_keywords: set[str]) -> tuple[bool, bool, str]:
    low = label.lower()
    for pattern, allowed_context, reason in CONTEXT_SPECIFIC_RULES:
        if re.search(pattern, low, flags=re.I):
            matched = bool(context_keywords & allowed_context)
            return True, matched, reason
    return False, True, "not_context_specific"


def context_families_from_text(text: str) -> set[str]:
    low = str(text).lower()
    out: set[str] = set()
    for family, patterns in CANCER_CONTEXT_FAMILY_PATTERNS.items():
        if any(re.search(pattern, low, flags=re.I) for pattern in patterns):
            out.add(family)
    return out


def cancer_context_compatibility(
    *,
    label: str,
    cell_type: str,
    tissue_class: str,
    tissue_type: str,
    cancer_type: str,
    context_keywords: set[str],
) -> tuple[bool, str, set[str], set[str], bool]:
    """Check whether an exact cancer-state label comes from a compatible cancer context.

    This gate is intentionally narrow. Broad normal-lineage labels are transferable
    across tissues and are not blocked. The gate activates only when the candidate
    record itself is cancer-derived or the label is explicitly malignant/cancer-specific.
    """
    dataset_families = context_families_from_text(" ".join(sorted(context_keywords)))
    candidate_text = f"{label} {cell_type} {tissue_class} {tissue_type} {cancer_type}"
    candidate_families = context_families_from_text(candidate_text)

    cancer_meta = f"{cell_type} {cancer_type}".lower()
    cancer_derived = bool(
        re.search(
            r"cancer|tumou?r|carcinoma|adenocarcinoma|melanoma|sarcoma|leukemia|leukaemia|lymphoma|malignant|pdac|nsclc|sclc",
            cancer_meta,
            flags=re.I,
        )
    ) and not bool(re.fullmatch(r"\s*(normal|none|nan)?\s*", str(cancer_type), flags=re.I))

    label_is_cancer_specific = bool(
        re.search(
            r"adenocarcinoma|carcinoma|melanoma|leukemia|leukaemia|lymphoma|hodgkin|reed.?sternberg|"
            r"breast cancer|pancreatic|pdac|gastric cancer|colorectal cancer|renal cancer|prostate cancer",
            label,
            flags=re.I,
        )
    )
    gate_active = cancer_derived or label_is_cancer_specific

    if not gate_active:
        return True, "not_cancer_context_specific", candidate_families, dataset_families, False
    if not dataset_families or not candidate_families:
        # Unknown context should not create a false mismatch; other evidence gates still apply.
        return True, "cancer_context_unresolved", candidate_families, dataset_families, True

    matched = bool(candidate_families & dataset_families)
    reason = "cancer_context_match" if matched else "cancer_context_mismatch"
    return matched, reason, candidate_families, dataset_families, True


def label_state_tags(label: str) -> set[str]:
    low = str(label).lower()
    tags: set[str] = set()
    if re.search(r"cytotoxic|effector cd8|cd8.*effector", low):
        tags.add("cytotoxic_t")
    if re.search(r"central memory|effector memory|memory.*t|\btcm\b|\btem\b|resident memory", low):
        tags.add("memory_t")
    if re.search(r"\bnaive t|na[iï]ve t|recent thymic.*emigrant", low):
        tags.add("naive_t")
    if re.search(r"treg|regulatory.*t", low):
        tags.add("regulatory_t")
    if re.search(r"proliferat|cycling|cell cycle|mitotic", low):
        tags.add("proliferative")
    if re.search(r"stem|progenitor", low):
        tags.add("stem_progenitor")
    if re.search(r"basal-like|basal epithelial|myo-epithelial", low):
        tags.add("basal_epithelial")
    if re.search(r"lymphatic endothelial", low):
        tags.add("lymphatic_endothelial")
    if re.search(r"pro-inflammatory macrophage|inflammatory macrophage|inflammatory granulocyte|inflammatory neutrophil", low):
        tags.add("inflammatory_myeloid")
    if re.search(r"m2-like|\bm2\b", low):
        tags.add("m2_macrophage")
    return tags


def within_major_state_concordance(
    *,
    v5_detail: str,
    candidate_label: str,
    genes: set[str],
    v5_major: str,
    candidate_major: str | None,
) -> tuple[bool, str, int, int, str]:
    """Detect evidence-poor state replacement inside the same major lineage.

    Example: Cytotoxic T/NK-like -> CD4 central-memory T is not accepted merely
    because both belong to T/NK-like. A conflicting candidate state must have at
    least two supporting markers and the conflicting v5 state must have zero support.
    """
    if candidate_major is None or normalize_major(v5_major) != normalize_major(candidate_major):
        return True, "different_or_unclassified_major", 0, 0, ""

    v5_tags = label_state_tags(v5_detail)
    cand_tags = label_state_tags(candidate_label)
    if not v5_tags or not cand_tags:
        return True, "no_state_conflict_detected", 0, 0, ""

    conflicts: list[tuple[str, str]] = []
    for vtag in v5_tags:
        for ctag in cand_tags:
            if frozenset({vtag, ctag}) in MUTUALLY_CONFLICTING_STATE_PAIRS:
                conflicts.append((vtag, ctag))

    if not conflicts:
        return True, "no_state_conflict_detected", 0, 0, ""

    best_candidate_hits = 0
    best_v5_hits = 0
    labels: list[str] = []
    for vtag, ctag in conflicts:
        v_hits = len(genes & STATE_MARKER_SETS.get(vtag, set()))
        c_hits = len(genes & STATE_MARKER_SETS.get(ctag, set()))
        best_candidate_hits = max(best_candidate_hits, c_hits)
        best_v5_hits = max(best_v5_hits, v_hits)
        labels.append(f"{vtag}->{ctag}")

    conflict_text = ";".join(labels)
    if best_candidate_hits >= 2 and best_v5_hits == 0:
        return True, "candidate_gene_supported_state_override", best_candidate_hits, best_v5_hits, conflict_text

    return False, "within_major_state_conflict", best_candidate_hits, best_v5_hits, conflict_text


def subtype_state_gate(label: str, genes: set[str]) -> tuple[bool, str, int]:
    """Require marker support for every highly specific state term in a label.

    Compound labels must pass all applicable gates. For example, a
    ``central memory T helper 1`` label must have both memory-T and Th1 evidence.
    """
    low = label.lower()
    checks: list[tuple[str, bool, int]] = []

    def add(name: str, marker_set: set[str], min_hits: int = 1) -> None:
        hits = len(genes & marker_set)
        checks.append((name, hits >= min_hits, hits))

    if re.search(r"proliferat|cycling|cell cycle|mitotic", low):
        add("proliferation_marker_gate", PROLIFERATION_GENES, 1)

    if re.search(r"stem|progenitor", low):
        add("stem_progenitor_marker_gate", STEM_PROGENITOR_GENES, 1)

    if re.search(r"treg|regulatory.*t", low):
        add("treg_marker_gate", TREG_GENES, 1)

    if re.search(r"effector cd8|cd8.*effector", low):
        cyt_hits = len(genes & CYTOTOXIC_GENES)
        has_cd8 = bool(genes & {"CD8A", "CD8B"})
        checks.append(("effector_cd8_marker_gate", has_cd8 or cyt_hits >= 2, cyt_hits + int(has_cd8)))
    elif re.search(r"cytotoxic", low):
        add("cytotoxic_marker_gate", CYTOTOXIC_GENES, 1)

    # TRM is substantially more specific than generic memory-T annotation.
    # Require at least one canonical retention marker and at least two total TRM
    # support markers; generic CCR7/IL7R/CCL5 alone is not enough.
    if re.search(r"tissue[- ]resident memory|resident memory|\btrm\b", low):
        core_hits = len(genes & TRM_CORE_GENES)
        support_hits = len(genes & TRM_SUPPORT_GENES)
        checks.append((
            "trm_marker_gate",
            core_hits >= 1 and support_hits >= 2,
            support_hits,
        ))
    elif re.search(r"memory.*t|\btcm\b|\btem\b", low):
        add("memory_t_marker_gate", MEMORY_T_GENES, 1)

    if re.search(r"\bnaive t|na[iï]ve t|recent thymic.*emigrant", low):
        add("naive_t_marker_gate", NAIVE_T_GENES, 2)

    if re.search(r"innate lymphoid|\bilc(?:1|2|3)?\b", low):
        add("ilc_marker_gate", ILC_GENES, 2)

    if re.search(r"th17|t helper ?17", low):
        add("th17_marker_gate", {"IL17A", "IL17F", "RORC", "CCR6", "KLRB1"}, 1)

    if re.search(r"th1|t helper 1", low):
        add("th1_marker_gate", {"TBX21", "IFNG", "CXCR3", "STAT4", "IL12RB2"}, 1)

    if re.search(r"double-positive t", low):
        cd4_hit = int("CD4" in genes)
        cd8_hit = int(bool(genes & {"CD8A", "CD8B"}))
        checks.append(("double_positive_t_gate", cd4_hit == 1 and cd8_hit == 1, cd4_hit + cd8_hit))

    if re.search(r"chronically activated.*t|activated cd4|activated cd8", low):
        add(
            "activated_t_marker_gate",
            {"CD69", "HLA-DRA", "PDCD1", "LAG3", "HAVCR2", "CTLA4", "TIGIT", "TOX", "NR4A1"},
            1,
        )

    if re.search(r"lymphatic endothelial", low):
        add("lymphatic_endothelial_marker_gate", LYMPHATIC_ENDOTHELIAL_GENES, 2)

    if re.search(r"sinusoidal endothelial", low):
        add(
            "sinusoidal_endothelial_marker_gate",
            {"LYVE1", "STAB2", "CLEC4G", "FCGR2B", "EMCN", "PLVAP", "PECAM1", "VWF"},
            2,
        )

    if re.search(r"activated dendritic", low):
        add("activated_dendritic_marker_gate", {"CCR7", "CD83", "LAMP3"}, 1)

    if re.search(r"dendritic cell 2|cdc2", low):
        add("cdc2_marker_gate", {"CD1C", "FCER1A", "CLEC10A"}, 1)

    if re.search(r"luminal epithelial", low):
        add("luminal_epithelial_marker_gate", {"EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1", "KRT20"}, 1)

    if re.search(r"basal-like|basal epithelial|myo-epithelial", low):
        add("basal_epithelial_marker_gate", {"KRT5", "KRT14", "KRT17", "TP63"}, 2)

    if re.search(r"pro-inflammatory macrophage|inflammatory macrophage", low):
        add("inflammatory_myeloid_marker_gate", INFLAMMATORY_MYELOID_GENES, 1)

    if re.search(r"smooth muscle|contractile", low):
        add("contractile_marker_gate", CONTRACTILE_GENES, 2)

    if re.search(r"plasmablast|plasma cell", low):
        add("plasma_marker_gate", PLASMA_GENES, 2)

    if re.search(r"\bi?caf\b|myofibroblastic.*caf|inflammatory.*caf|cancer.associated fibroblast", low):
        add("caf_marker_gate", CAF_GENES, 2)

    if re.search(r"adenocarcinoma|carcinoma|hodgkin|reed.?sternberg|leukemia|malignant", low):
        add("malignant_specific_marker_gate", MAJOR_GENE_SETS["Tumor/epithelial-like"], 1)

    if not checks:
        return True, "no_specific_state_gate", 0

    passed = all(ok for _, ok, _ in checks)
    reason = ";".join(name for name, _, _ in checks)
    total_hits = sum(hits for _, _, hits in checks)
    return passed, reason, total_hits


def label_quality_block(label: str) -> tuple[bool, str]:
    low = label.strip().lower()
    if re.fullmatch(r"sex\+\s*cell", low):
        return True, "opaque_cluster_label"
    if re.fullmatch(r"unknown|unclassified|undefined|other|mixed(?: cell)?", low):
        return True, "uninformative_label"
    return False, "label_quality_ok"


def build_cellmarker_metadata(marker_table: Path, sheet_name: str | int = 0) -> pd.DataFrame:
    df = pd.read_excel(marker_table, sheet_name=sheet_name)
    df.columns = [str(c).strip() for c in df.columns]
    if "cell_name" not in df.columns:
        raise ValueError("CellMarker table is missing required column: cell_name")
    if "species" in df.columns:
        df = df[df["species"].astype(str).str.contains("Human", case=False, na=False)].copy()

    keep = [
        c for c in [
            "cell_name", "cell_type", "cellontology_id", "tissue_class", "tissue_type",
            "cancer_type", "Symbol", "marker", "PMID", "journal", "year",
        ] if c in df.columns
    ]
    df = df[keep].copy()
    df["cell_name"] = df["cell_name"].astype(str).str.strip()
    df = df[~df["cell_name"].str.lower().isin({"", "nan", "none", "null"})]

    rows: list[dict[str, Any]] = []
    for label, sub in df.groupby("cell_name", sort=False):
        genes: set[str] = set()
        for col in [c for c in ["Symbol", "marker"] if c in sub.columns]:
            for value in sub[col].dropna().tolist():
                genes |= split_symbols(value)
        rows.append({
            "cellmarker_detailed_label": label,
            "cellmarker_cell_type": mode_clean(sub["cell_type"]) if "cell_type" in sub else "",
            "cellmarker_cellontology_id": mode_clean(sub["cellontology_id"]) if "cellontology_id" in sub else "",
            "cellmarker_tissue_class": mode_clean(sub["tissue_class"]) if "tissue_class" in sub else "",
            "cellmarker_tissue_type": mode_clean(sub["tissue_type"]) if "tissue_type" in sub else "",
            "cellmarker_cancer_type": mode_clean(sub["cancer_type"]) if "cancer_type" in sub else "",
            "cellmarker_n_database_markers": len(genes),
            "cellmarker_database_markers": ";".join(sorted(genes)),
            "cellmarker_n_records": len(sub),
        })
    return pd.DataFrame(rows)


def score_candidate(
    row: pd.Series,
    v5_major: str,
    v5_detailed: str,
    v5_reliability: str,
    context_keywords: set[str],
) -> dict[str, Any]:
    label = str(row.get("marker_label", row.get("raw_marker_label", ""))).strip()
    cell_type = str(row.get("marker_cell_type", row.get("raw_marker_cell_type", ""))).strip()
    tissue_class = str(row.get("marker_tissue_class", row.get("raw_marker_tissue_class", ""))).strip()
    tissue_type = str(row.get("marker_tissue_type", row.get("raw_marker_tissue_type", ""))).strip()
    cancer_type = str(row.get("marker_cancer_type", row.get("raw_marker_cancer_type", ""))).strip()

    genes = split_symbols(row.get("matched_symbols", "")) | split_symbols(row.get("present_genes", ""))
    major_norm = normalize_major(v5_major)
    v5_detail = str(v5_detailed)
    cand_major = classify_candidate_major(label, cell_type)
    inferred_major, inferred_hits = best_gene_major(genes)

    # Only infer an otherwise unknown candidate lineage from genes when at least
    # two lineage markers support the same family. A special strong-unanchored
    # path is handled later for Microenvironment-associated nodes.
    if cand_major is None and inferred_hits >= 2:
        cand_major = inferred_major
        major_inference_source = "gene_inferred"
    else:
        major_inference_source = "label_or_cell_type" if cand_major else "unclassified"

    major_gene_hits = len(genes & MAJOR_GENE_SETS.get(major_norm, set()))
    candidate_gene_hits = len(genes & MAJOR_GENE_SETS.get(cand_major, set())) if cand_major else 0
    proliferation_hits = len(genes & PROLIFERATION_GENES)

    is_compatible = cand_major == major_norm
    proliferation_bridge = False
    if cand_major == "Proliferative-like" and major_norm in {
        "Tumor/epithelial-like", "T/NK-like", "B/plasma-like", "Fibroblast/CAF-like"
    }:
        # Cross-lineage proliferation is accepted only with actual cell-cycle genes.
        proliferation_bridge = proliferation_hits >= 1
        is_compatible = proliferation_bridge

    raw_score = num(row.get("marker_score", 0.0))
    n_markers = int(num(row.get("n_markers_present", 0), 0))
    rank = int(num(row.get("rank", 99), 99))

    label_hard_off = has_any(f"{label} {cell_type}", HARD_LABEL_PATTERNS)
    context_specific, context_match, context_reason = context_specificity(label, context_keywords)
    state_gate_pass, state_gate_reason, state_marker_hits = subtype_state_gate(label, genes)
    cancer_context_match, cancer_context_reason, candidate_cancer_families, dataset_context_families, cancer_context_gate_active = (
        cancer_context_compatibility(
            label=label,
            cell_type=cell_type,
            tissue_class=tissue_class,
            tissue_type=tissue_type,
            cancer_type=cancer_type,
            context_keywords=context_keywords,
        )
    )
    state_concordance_pass, state_concordance_reason, candidate_state_hits, v5_state_hits, state_conflict = (
        within_major_state_concordance(
            v5_detail=v5_detail,
            candidate_label=label,
            genes=genes,
            v5_major=major_norm,
            candidate_major=cand_major,
        )
    )
    quality_blocked, quality_block_reason = label_quality_block(label)
    anchor_contradiction = bool(
        major_norm == "Tumor/epithelial-like" and re.search(r"non[- ]?malignant|normal epithelial", label, flags=re.I)
    )

    strong_unanchored = (
        major_norm == "Microenvironment-associated"
        and cand_major not in {None, "Unclassified"}
        and raw_score >= 3.0
        and n_markers >= 2
        and max(candidate_gene_hits, inferred_hits) >= 1
        and state_gate_pass
        and state_concordance_pass
        and cancer_context_match
        and (not context_specific or context_match)
    )

    prior_bonus = {
        "high": 1.80,
        "medium": 1.35,
        "low": 0.80,
        "anchor_only": 0.45,
    }.get(str(v5_reliability).lower(), 1.00)

    adjusted = raw_score
    adjusted += prior_bonus if is_compatible else (-0.20 if strong_unanchored else -0.80)
    adjusted += min(major_gene_hits, 4) * 0.50
    adjusted += min(candidate_gene_hits, 4) * 0.35
    adjusted += min(n_markers, 6) * 0.10
    adjusted -= max(rank - 1, 0) * 0.08
    if label_hard_off:
        adjusted -= 3.0
    if context_specific and not context_match:
        adjusted -= 2.0
    if not state_gate_pass:
        adjusted -= 2.5
    if not cancer_context_match:
        adjusted -= 3.0
    if not state_concordance_pass:
        adjusted -= 2.5

    eligible, rejection_reason = exact_eligibility(
        v5_major=major_norm,
        v5_reliability=str(v5_reliability).lower(),
        is_compatible=is_compatible,
        strong_unanchored=strong_unanchored,
        raw_score=raw_score,
        n_markers=n_markers,
        major_gene_hits=major_gene_hits,
        candidate_gene_hits=candidate_gene_hits,
        label_hard_off=label_hard_off,
        context_specific=context_specific,
        context_match=context_match,
        cancer_context_match=cancer_context_match,
        state_gate_pass=state_gate_pass,
        state_concordance_pass=state_concordance_pass,
        anchor_contradiction=anchor_contradiction,
        quality_blocked=quality_blocked,
    )

    return {
        "candidate_major": cand_major or "Unclassified",
        "candidate_major_inference_source": major_inference_source,
        "major_compatible": bool(is_compatible),
        "strong_unanchored_candidate": bool(strong_unanchored),
        "major_gene_hits": int(major_gene_hits),
        "candidate_gene_hits": int(candidate_gene_hits),
        "best_gene_major": inferred_major,
        "best_gene_major_hits": int(inferred_hits),
        "proliferation_hits": int(proliferation_hits),
        "proliferation_bridge": bool(proliferation_bridge),
        "label_hard_off": bool(label_hard_off),
        "context_specific_label": bool(context_specific),
        "context_match": bool(context_match),
        "context_reason": context_reason,
        "cancer_context_gate_active": bool(cancer_context_gate_active),
        "cancer_context_match": bool(cancer_context_match),
        "cancer_context_reason": cancer_context_reason,
        "candidate_cancer_families": ";".join(sorted(candidate_cancer_families)),
        "dataset_context_families": ";".join(sorted(dataset_context_families)),
        "state_gate_pass": bool(state_gate_pass),
        "state_gate_reason": state_gate_reason,
        "state_marker_hits": int(state_marker_hits),
        "state_concordance_pass": bool(state_concordance_pass),
        "state_concordance_reason": state_concordance_reason,
        "candidate_state_hits": int(candidate_state_hits),
        "v5_state_hits": int(v5_state_hits),
        "state_conflict": state_conflict,
        "anchor_contradiction": bool(anchor_contradiction),
        "quality_blocked": bool(quality_blocked),
        "quality_block_reason": quality_block_reason,
        "exact_eligible": bool(eligible),
        "exact_rejection_reason": rejection_reason,
        "detailed_adjusted_score": float(adjusted),
    }


def exact_eligibility(
    *,
    v5_major: str,
    v5_reliability: str,
    is_compatible: bool,
    strong_unanchored: bool,
    raw_score: float,
    n_markers: int,
    major_gene_hits: int,
    candidate_gene_hits: int,
    label_hard_off: bool,
    context_specific: bool,
    context_match: bool,
    cancer_context_match: bool,
    state_gate_pass: bool,
    state_concordance_pass: bool,
    anchor_contradiction: bool,
    quality_blocked: bool,
) -> tuple[bool, str]:
    if quality_blocked:
        return False, "low_information_or_opaque_label"
    if label_hard_off:
        return False, "hard_off_label"
    if context_specific and not context_match:
        return False, "dataset_context_mismatch"
    if not cancer_context_match:
        return False, "cancer_context_mismatch"
    if not state_gate_pass:
        return False, "specific_state_marker_gate_failed"
    if not state_concordance_pass:
        return False, "within_major_state_conflict"
    if anchor_contradiction:
        return False, "label_contradicts_tumor_anchor"
    if not is_compatible and not strong_unanchored:
        return False, "major_incompatible"

    if strong_unanchored:
        return True, "eligible_strong_unanchored"

    if v5_reliability == "high":
        if n_markers >= 2 and (candidate_gene_hits >= 1 or major_gene_hits >= 1):
            return True, "eligible_high_anchor"
        return False, "insufficient_lineage_marker_support"

    if v5_reliability == "medium":
        medium_supported = (
            (n_markers >= 2 and candidate_gene_hits >= 2)
            or (n_markers >= 3 and candidate_gene_hits >= 1)
        )
        if medium_supported and raw_score >= 0.50:
            return True, "eligible_medium_anchor"
        return False, "insufficient_medium_anchor_evidence"

    # Low or anchor-only labels require substantially stronger evidence.
    if n_markers >= 3 and candidate_gene_hits >= 2 and raw_score >= 1.00:
        return True, "eligible_weak_anchor_strong_evidence"
    return False, "insufficient_weak_anchor_evidence"


def choose_detailed_candidate(
    group: pd.DataFrame,
    v5_row: pd.Series,
    context_keywords: set[str],
) -> tuple[pd.Series | None, pd.DataFrame, str]:
    v5_major = str(v5_row.get("tme_major_label", "Microenvironment-associated"))
    v5_detailed = str(v5_row.get("tme_detailed_label", v5_major))
    v5_reliability = str(v5_row.get("tme_reliability", "low"))

    scored_rows: list[pd.Series] = []
    for _, r in group.iterrows():
        rr = r.copy()
        info = score_candidate(rr, v5_major, v5_detailed, v5_reliability, context_keywords)
        for k, v in info.items():
            rr[k] = v
        scored_rows.append(rr)

    cand = pd.DataFrame(scored_rows)
    if cand.empty:
        return None, cand, "no_v3_candidates"

    cand = cand.sort_values(
        ["detailed_adjusted_score", "candidate_gene_hits", "major_gene_hits", "marker_score", "n_markers_present", "rank"],
        ascending=[False, False, False, False, False, True],
    ).reset_index(drop=True)

    eligible = cand[cand["exact_eligible"].astype(bool)].copy()
    if eligible.empty:
        return None, cand, "no_exact_candidate_passed_evidence_gates"

    best = eligible.iloc[0].copy()
    second_score = float(eligible.iloc[1]["detailed_adjusted_score"]) if len(eligible) > 1 else np.nan
    adjusted_gap = float(best["detailed_adjusted_score"] - second_score) if np.isfinite(second_score) else np.nan

    rel = v5_reliability.lower()
    n_markers = int(num(best.get("n_markers_present", 0), 0))
    candidate_hits = int(num(best.get("candidate_gene_hits", 0), 0))
    state_hits = int(num(best.get("state_marker_hits", 0), 0))
    strong_unanchored = bool(best.get("strong_unanchored_candidate", False))

    if (
        (rel == "high" and n_markers >= 3 and candidate_hits >= 2)
        or (rel == "medium" and n_markers >= 3 and candidate_hits >= 2 and num(best.get("marker_score"), 0) >= 1.0)
        or (strong_unanchored and n_markers >= 3 and max(candidate_hits, state_hits) >= 2)
    ):
        confidence = "high"
    else:
        confidence = "medium"

    best["detailed_confidence"] = confidence
    best["detailed_adjusted_gap"] = adjusted_gap
    return best, cand, str(best.get("exact_rejection_reason", "eligible"))


def process_dataset(
    project_root: Path,
    dataset: str,
    marker_meta: pd.DataFrame,
    marker_table: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    v3_base = args.v3_root if args.v3_root.is_absolute() else project_root / args.v3_root
    v5_base = args.v5_root if args.v5_root.is_absolute() else project_root / args.v5_root
    out_base = args.out_root if args.out_root.is_absolute() else project_root / args.out_root

    v3_dir = v3_base / dataset
    v5_dir = v5_base / dataset
    out_dir = out_base / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    v3_best_path = v3_dir / f"{dataset}_node_marker_annotation_v3.csv"
    v3_long_path = v3_dir / f"{dataset}_node_marker_top_labels_long_v3.csv"
    v5_best_path = v5_dir / f"{dataset}_node_marker_annotation_v5.csv"

    for p in [v3_best_path, v3_long_path, v5_best_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Required annotation input not found: {p}")

    v3_best = pd.read_csv(v3_best_path)
    v3_long = pd.read_csv(v3_long_path)
    v5_best = pd.read_csv(v5_best_path)

    for df, name in [(v3_best, "v3 best"), (v3_long, "v3 long"), (v5_best, "v5 best")]:
        if "node" not in df.columns:
            raise ValueError(f"{name} file is missing required column: node")
        df["node"] = df["node"].map(parse_int)
        df.dropna(subset=["node"], inplace=True)
        df["node"] = df["node"].astype(int)

    context_keywords = infer_context_keywords(dataset, args.context_keywords)
    v5_lookup = v5_best.drop_duplicates("node").set_index("node")
    best_rows: list[dict[str, Any]] = []
    audit_rows: list[pd.DataFrame] = []

    candidate_counts = v3_long.groupby("node").size()
    min_candidates = int(candidate_counts.min()) if len(candidate_counts) else 0
    median_candidates = float(candidate_counts.median()) if len(candidate_counts) else 0.0
    if median_candidates < args.recommended_candidate_pool:
        print(
            f"[WARN] {dataset}: median v3 candidate pool is only {median_candidates:.0f} per node. "
            f"For stronger detailed-label coverage, rerun v3 with --top-k {args.recommended_candidate_pool}.",
            flush=True,
        )

    for node, group in v3_long.groupby("node", sort=True):
        node = int(node)
        if node not in v5_lookup.index:
            continue
        v5_row = v5_lookup.loc[node]
        if isinstance(v5_row, pd.DataFrame):
            v5_row = v5_row.iloc[0]

        exact_best, cand, selection_note = choose_detailed_candidate(group, v5_row, context_keywords)
        fallback_label = str(v5_row.get("tme_detailed_label", "")).strip()
        if not fallback_label or fallback_label.lower() in {"nan", "none", "null"}:
            fallback_label = str(v5_row.get("tme_major_label", "Microenvironment-associated")).strip()

        if exact_best is not None:
            exact_label = str(exact_best.get("marker_label", exact_best.get("raw_marker_label", ""))).strip()
            display_label = exact_label
            annotation_mode = "exact_cellmarker"
            detailed_confidence = str(exact_best.get("detailed_confidence", "medium"))
            display_source = "CellMarker exact cell_name"
            fallback_reason = ""
        else:
            exact_label = ""
            display_label = fallback_label
            annotation_mode = "v5_fallback"
            detailed_confidence = "fallback"
            display_source = "v5 TME detailed label fallback"
            fallback_reason = selection_note

        # Keep the best scored candidate for audit even when it is rejected.
        top_audit = cand.iloc[0] if not cand.empty else pd.Series(dtype=object)
        chosen = exact_best if exact_best is not None else top_audit

        row = {
            "dataset": dataset,
            "node": node,
            "node_name": str(v5_row.get("node_name", chosen.get("node_name", f"MC_{node:05d}"))),
            "existing_label": str(v5_row.get("existing_label", chosen.get("existing_label", ""))),
            "major_label": str(v5_row.get("tme_major_label", "")),
            "v5_detailed_label": str(v5_row.get("tme_detailed_label", "")),
            "v5_reliability": str(v5_row.get("tme_reliability", "")),
            "cellmarker_detailed_label": exact_label,
            "display_label": display_label,
            "annotation_mode": annotation_mode,
            "display_label_source": display_source,
            "detailed_confidence": detailed_confidence,
            "fallback_reason": fallback_reason,
            "candidate_major": str(chosen.get("candidate_major", "Unclassified")),
            "major_compatible": bool(chosen.get("major_compatible", False)),
            "strong_unanchored_candidate": bool(chosen.get("strong_unanchored_candidate", False)),
            "detailed_adjusted_score": num(chosen.get("detailed_adjusted_score", np.nan), np.nan),
            "detailed_adjusted_gap": num(chosen.get("detailed_adjusted_gap", np.nan), np.nan),
            "raw_marker_score": num(chosen.get("marker_score", np.nan), np.nan),
            "v3_rank": int(num(chosen.get("rank", 99), 99)),
            "n_markers_present": int(num(chosen.get("n_markers_present", 0), 0)),
            "major_gene_hits": int(num(chosen.get("major_gene_hits", 0), 0)),
            "candidate_gene_hits": int(num(chosen.get("candidate_gene_hits", 0), 0)),
            "state_marker_hits": int(num(chosen.get("state_marker_hits", 0), 0)),
            "matched_symbols": str(chosen.get("matched_symbols", "")),
            "present_genes": str(chosen.get("present_genes", "")),
            "context_specific_label": bool(chosen.get("context_specific_label", False)),
            "context_match": bool(chosen.get("context_match", True)),
            "cancer_context_gate_active": bool(chosen.get("cancer_context_gate_active", False)),
            "cancer_context_match": bool(chosen.get("cancer_context_match", True)),
            "cancer_context_reason": str(chosen.get("cancer_context_reason", "")),
            "candidate_cancer_families": str(chosen.get("candidate_cancer_families", "")),
            "dataset_context_families": str(chosen.get("dataset_context_families", "")),
            "state_gate_pass": bool(chosen.get("state_gate_pass", True)),
            "state_concordance_pass": bool(chosen.get("state_concordance_pass", True)),
            "state_concordance_reason": str(chosen.get("state_concordance_reason", "")),
            "candidate_state_hits": int(num(chosen.get("candidate_state_hits", 0), 0)),
            "v5_state_hits": int(num(chosen.get("v5_state_hits", 0), 0)),
            "state_conflict": str(chosen.get("state_conflict", "")),
            "best_rejected_candidate_label": "" if exact_best is not None else str(top_audit.get("marker_label", "")),
            "best_rejected_candidate_reason": "" if exact_best is not None else str(top_audit.get("exact_rejection_reason", "")),
            "marker_table": str(marker_table),
            "dataset_context_keywords": ";".join(sorted(context_keywords)),
            "label_source": "evidence-gated exact CellMarker label with v5 fallback",
        }
        best_rows.append(row)

        if not cand.empty:
            cand = cand.copy()
            cand["dataset"] = dataset
            cand["node"] = node
            cand["v5_major_label"] = str(v5_row.get("tme_major_label", ""))
            cand["v5_detailed_label"] = str(v5_row.get("tme_detailed_label", ""))
            cand["v5_reliability"] = str(v5_row.get("tme_reliability", ""))
            cand["selected_exact_v6_3"] = False
            if exact_best is not None:
                # Identify selected row by rank + label, robust to index reset.
                mask = (
                    cand["rank"].astype(int).eq(int(num(exact_best.get("rank", 99), 99)))
                    & cand["marker_label"].astype(str).eq(str(exact_best.get("marker_label", "")))
                )
                cand.loc[mask, "selected_exact_v6_3"] = True
            audit_rows.append(cand)

    best_df = pd.DataFrame(best_rows).sort_values("node").reset_index(drop=True)
    audit_df = pd.concat(audit_rows, ignore_index=True) if audit_rows else pd.DataFrame()
    if best_df.empty:
        raise ValueError(f"No v6.3 annotations generated for {dataset}")

    # Verify exact names only for rows that actually use an exact CellMarker label.
    best_df = best_df.merge(marker_meta, on="cellmarker_detailed_label", how="left", validate="m:1")
    best_df["exact_cellmarker_name_verified"] = (
        best_df["annotation_mode"].eq("exact_cellmarker") & best_df["cellmarker_n_records"].notna()
    )

    out_best = out_dir / f"{dataset}_node_cellmarker_detailed_annotation_v6_3.csv"
    out_audit = out_dir / f"{dataset}_node_cellmarker_candidate_audit_long_v6_3.csv"
    out_qc = out_dir / f"{dataset}_cellmarker_detailed_annotation_qc_v6_3.csv"

    best_df.to_csv(out_best, index=False, encoding="utf-8-sig")
    audit_df.to_csv(out_audit, index=False, encoding="utf-8-sig")

    exact_mask = best_df["annotation_mode"].eq("exact_cellmarker")
    fallback_mask = ~exact_mask
    qc = {
        "dataset": dataset,
        "n_nodes": len(best_df),
        "n_exact_cellmarker_selected": int(exact_mask.sum()),
        "n_v5_fallback": int(fallback_mask.sum()),
        "exact_selection_rate": float(exact_mask.mean()),
        "n_exact_name_verified": int(best_df["exact_cellmarker_name_verified"].sum()),
        "n_exact_high_confidence": int((exact_mask & best_df["detailed_confidence"].eq("high")).sum()),
        "n_exact_medium_confidence": int((exact_mask & best_df["detailed_confidence"].eq("medium")).sum()),
        "n_context_specific_exact_selected": int((exact_mask & best_df["context_specific_label"].astype(bool)).sum()),
        "n_context_mismatch_exact_selected": int((exact_mask & ~best_df["context_match"].astype(bool)).sum()),
        "n_state_gate_failed_exact_selected": int((exact_mask & ~best_df["state_gate_pass"].astype(bool)).sum()),
        "n_cancer_context_mismatch_exact_selected": int((exact_mask & ~best_df["cancer_context_match"].astype(bool)).sum()),
        "n_state_concordance_failed_exact_selected": int((exact_mask & ~best_df["state_concordance_pass"].astype(bool)).sum()),
        "n_cancer_context_rejected_candidates": int((~audit_df.get("cancer_context_match", pd.Series(dtype=bool)).astype(bool)).sum()) if not audit_df.empty else 0,
        "n_state_conflict_rejected_candidates": int((~audit_df.get("state_concordance_pass", pd.Series(dtype=bool)).astype(bool)).sum()) if not audit_df.empty else 0,
        "n_candidate_pool_min": min_candidates,
        "n_candidate_pool_median": median_candidates,
        "recommended_v3_top_k": int(args.recommended_candidate_pool),
        "top_display_labels": "; ".join(
            f"{k} (n={v})" for k, v in best_df["display_label"].value_counts().head(12).items()
        ),
        "top_exact_labels": "; ".join(
            f"{k} (n={v})" for k, v in best_df.loc[exact_mask, "cellmarker_detailed_label"].value_counts().head(12).items()
        ),
        "top_fallback_labels": "; ".join(
            f"{k} (n={v})" for k, v in best_df.loc[fallback_mask, "display_label"].value_counts().head(12).items()
        ),
        "fallback_reasons": "; ".join(
            f"{k} (n={v})" for k, v in best_df.loc[fallback_mask, "fallback_reason"].value_counts().items()
        ),
        "dataset_context_keywords": ";".join(sorted(context_keywords)),
        "output_dir": str(out_dir),
    }
    pd.DataFrame([qc]).to_csv(out_qc, index=False, encoding="utf-8-sig")
    return qc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Context-aware, state-concordant exact CellMarker detailed annotation for CASCAT metacells; "
            "falls back to v5 detailed labels when exact candidates are weak, off-context, or state-conflicting."
        )
    )
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--marker-table", type=Path, default=None)
    p.add_argument("--marker-sheet", default=0)
    p.add_argument(
        "--v3-root", type=Path,
        default=Path("data/标签/trajectory_marker_table_annotation_v3"),
    )
    p.add_argument(
        "--v5-root", type=Path,
        default=Path("data/标签/trajectory_marker_table_annotation_v5"),
    )
    p.add_argument(
        "--out-root", type=Path,
        default=Path("data/标签/trajectory_marker_cellmarker_detailed"),
    )
    p.add_argument(
        "--context-keywords", default="",
        help=(
            "Optional comma-separated dataset context keywords, e.g. breast,mammary or lung,pulmonary. "
            "Known xenium dataset names are inferred automatically."
        ),
    )
    p.add_argument(
        "--recommended-candidate-pool", type=int, default=30,
        help="Warn when the v3 long candidate table has fewer candidates per node than this value.",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()
    project_root = args.project_root.resolve()
    datasets = parse_datasets(args.datasets)
    marker_table = locate_marker_table(project_root, args.marker_table)

    print("[RUN] context-aware, state-concordant CellMarker detailed annotation v6.3", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] marker_table={marker_table}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    marker_meta = build_cellmarker_metadata(marker_table, args.marker_sheet)
    print(f"[INFO] exact human CellMarker cell_name labels loaded: {len(marker_meta)}", flush=True)

    out_base = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    out_base.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str, str]] = []
    for dataset in datasets:
        try:
            qc = process_dataset(project_root, dataset, marker_meta, marker_table, args)
            rows.append({"dataset": dataset, "status": "ok", **qc})
            print(
                f"[DONE] {dataset}: nodes={qc['n_nodes']}, exact={qc['n_exact_cellmarker_selected']}, "
                f"fallback={qc['n_v5_fallback']}, high={qc['n_exact_high_confidence']}, "
                f"medium={qc['n_exact_medium_confidence']}",
                flush=True,
            )
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            rows.append({"dataset": dataset, "status": "failed", "message": f"{type(exc).__name__}: {exc}"})
            print(f"[FAIL] {dataset}: {type(exc).__name__}: {exc}", flush=True)

    pd.DataFrame(rows).to_csv(
        out_base / "run_manifest_trajectory_marker_cellmarker_detailed_v6_3.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if failures:
        print("\n[FAILURES]", flush=True)
        for f in failures:
            print(f, flush=True)
        return 1

    print("\n[DONE] all requested datasets completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
