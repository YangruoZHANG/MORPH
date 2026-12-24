# AMCP real-data result provenance

Source: the author's separate `AMCP/` working directory. Numeric outputs were copied byte-for-byte; generated PNG/PDF previews were omitted.

`real_data/` contains the saved numeric outputs for the seven real datasets in MORPH Table 1. `algorithm/amcp/cluster_mappings/` contains the seven cell-to-cluster mappings associated with the MetaCell runs. The implementation files match the author's source directory byte-for-byte.

For each dataset, `selected_roots.csv`, `method_metadata.json`, `adaptive_root_number_search.csv`, `candidate_roots.csv`, `multiscale_source_basins.csv`, and the score tables preserve the root-selection evidence. All seven metadata files identify algorithm version `2.1-multiscale-basin-coarse-coverage` and `root_source=method_native`. The selected root IDs agree with MORPH Table 1; the breast coordinates agree with the author's frozen breast root-input table.

These are saved outputs, not a fresh rerun. The metadata records historical `/workspace/spatial_cell_annotator/.../annotated_data.h5ad` paths. The source H5AD files, exact input hashes, and a validated seven-dataset rerun command are still needed to establish independent end-to-end reproducibility. Synthetic S2 anchor recovery (12/17) is outside this real-data result set.
