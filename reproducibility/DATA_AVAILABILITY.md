# Data availability

We provide the exact available copies used for analysis in the full submission archive. [RAW_INPUT_MANIFEST.csv](RAW_INPUT_MANIFEST.csv) records the path, byte count and SHA-256 for each retained raw input. [FILE_MANIFEST.csv](FILE_MANIFEST.csv) describes the files distributed in the current location. GitHub contains a compact selection of processed inputs, reproducibility code and statistical results.

| Data collection | Access |
| --- | --- |
| Xenium breast original same-section cells and molecule records | [Zenodo record 10076046](https://zenodo.org/records/10076046). The supplementary reference directory provides the exact verified file records. |
| Other public GEO datasets used in supplementary trajectory exports | [GSE193460](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193460), [GSE245582](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245582). |
| B-cell external references | [GSE219011](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE219011), [GSE194123](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194123), [GSE242330](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242330). Study and sample overlap is documented in the biological dataset audit. |
| Stromal and tumour atlas or disease references | [GSE110021](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE110021), [GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078), [GSE3893](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE3893), [GSE66301](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE66301), [GSE41227](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41227), [GSE59246](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE59246), [GSE195861](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE195861). |
| Locally standardized H5AD inputs | Exact retained artifacts are included in the full archive. The `GSE.h5ad` alias has no verified accession crosswalk. Re-downloading upstream files does not necessarily reproduce the bytes of standardized H5AD files. |
| Synthetic truth and cases | The full archive stores seeds, generators, serialized truth, per-case inputs and outputs. The GitHub release material stores the corresponding generators, configurations, seeds and consolidated outputs. |

Sources and sample mappings are additionally recorded in the biological validation statistical-input manifests and dataset audit. Original third-party data remain subject to their respective source terms.
