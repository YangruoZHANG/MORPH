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

The example shows the command-line interface. Reproducing a deposited file requires its original source matrix, the matching marker workbook and the dataset-specific filtering parameters.

## Annotated inputs for MORPH AMCP

The six author-annotated H5AD files used as AMCP inputs were uploaded to Zenodo as [10.5281/zenodo.25624256](https://doi.org/10.5281/zenodo.25624256). The record is currently a draft and has not been published. The DOI may not resolve publicly until the record is published.

The files are `breast.h5ad`, `lung.h5ad`, `melanoma.h5ad`, `pancreatic.h5ad`, `GSE193460.h5ad`, and `GSE245582.h5ad`. See `data/annotation_inputs/spatial_cell_annotator/input_manifest.json` for byte sizes, SHA256 checksums, and original output directory names.

These files are Stage 6 `annotated_data.h5ad` outputs. They contain annotation columns in `adata.obs`, including the final coarse label `cell_type`. The original GEO/10x matrices and CellMarker workbook are separate inputs and are not included in this deposit.

After the record is published, download the desired file from Zenodo and pass its local path to AMCP. For example, from the repository root

```sh
python algorithm/amcp/run_root_finder.py --h5ad /path/to/breast.h5ad --dataset-name xenium_breast --n-clusters 64 --clustering-method metacell_file --metacell-dir algorithm/amcp --output-dir /path/to/new_amcp_output
```

The marker workbook, generated figures, Python bytecode, notebook checkpoints, and compressed duplicates are excluded from the code directory.
