# AMCP root selection

`run_root_finder.py` is the command-line entry point. The seven saved real-data runs used the `metacell_file` clustering option, algorithm version `2.1-multiscale-basin-coarse-coverage`, and the mappings in `cluster_mappings/`. Their numeric outputs are in `../../results/amcp/real_data/`.

Example from the MORPH repository root, after obtaining the corresponding processed H5AD:

```sh
python algorithm/amcp/run_root_finder.py --h5ad /path/to/annotated_data.h5ad --dataset-name xenium_breast --n-clusters 64 --clustering-method metacell_file --metacell-dir algorithm/amcp --output-dir /path/to/new_amcp_output
```

The historical input H5AD paths recorded in the result metadata are not portable. The exact input files and checksums have not yet been supplied, so the deposited outputs establish Table 1 provenance but not an independent raw-input rerun. Synthetic S2 anchor recovery and downstream forest refitting require separate validation. The real-data source scores and selected-root p-values are descriptive; choosing and testing roots on the same data is not independent significance evidence.
