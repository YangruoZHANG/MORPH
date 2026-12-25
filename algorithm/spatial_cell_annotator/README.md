# Spatial Cell Annotator

This package contains the six-stage author annotation workflow used before AMCP root selection: marker cleaning, gene matching, marker scoring, spatial correction, visualization, and H5AD/report export. It is the upstream annotation step; AMCP consumes its `annotated_data.h5ad` output.

## Run

Install the dependencies in `requirements.txt`. The marker workbook is not included because its redistribution terms have not been established; provide a local CellMarker workbook with the expected `human` sheet and columns used by Stage 1. The original source workbook SHA256 is recorded in the input manifest.

```sh
python algorithm/spatial_cell_annotator/run_pipeline.py \
  --xlsx /path/to/Cell_marker_Human.xlsx \
  --h5ad /path/to/source_spatial_matrix.h5ad \
  --output /path/to/annotation_output \
  --tissue Breast \
  --cancer-type "Breast cancer" Normal
```

Dataset-specific original inputs, filters, and commands must be recorded before claiming the deposited annotated files can be regenerated. The scripts and current annotated outputs are available from this repository; the original GEO/10x source matrices and the exact marker workbook are separate inputs.

## Annotated outputs

Annotated H5AD files are stored under `data/annotation_inputs/spatial_cell_annotator/datasets/` with Git LFS. See `input_manifest.json` for their original output directory names, sizes, and SHA256 checksums. There are seven outputs in the supplied folder; the mapping between these seven outputs and the six AMCP root-selection inputs is not fully established. In particular, `output_GSE_merge` is an unverified local alias and `output_GSE193460_merge` may be an additional dataset. Do not treat all seven as the six confirmed AMCP inputs until the saved AMCP run metadata is reconciled.

The marker workbook `Cell_marker_Human.xlsx`, generated figures, Python bytecode, notebook checkpoints, and compressed duplicates are excluded from this code directory. Annotation summaries and reports can be used as supporting provenance after their dataset mapping is verified.
