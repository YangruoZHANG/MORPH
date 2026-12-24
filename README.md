# MORPH

MORPH reconstructs root-conditioned state forests from spatial transcriptomics. We provide the implementation, exact analysis inputs where available, principal results, figure source data, and commands for reproducing the analyses.

[Reproduction guide](docs/reproduce.md) · [Data availability](DATA_AVAILABILITY.md) · [中文说明](docs/README.zh-CN.md) · [Citation](CITATION.cff)

| Directory | Contents |
| --- | --- |
| [algorithm/](algorithm/) | MORPH forest construction and the programme holdout analysis |
| [data/](data/) | Exact breast counts, state and root inputs, and an input manifest |
| [results/](results/) | Breast forests, complete programme catalogue, spatial enrichment and supplementary trajectory tables |
| [figures/](figures/) | Main and supporting figures, final figure sources and redraw commands |
| [analyses/](analyses/) | Biological reference comparisons, R1 holdout and thinning, and conditional-rank calibration |
| [modules/candidate_contacts/](modules/candidate_contacts/) | Reproduction of the descriptive breast ligand–receptor contacts |
| [benchmark/](benchmark/) | Supplied-root simulation benchmark, trajectory evaluation, the 240-case matched comparison, the V4 event-local CMI-E A/B/C cohort, the linked 42-case ablation, and the earlier cross-tree simulations |

## Start here

Use Python 3.13.9. Create an isolated environment and install the requirements for the selected analysis. Run commands that write outputs from a separate working copy.

```sh
python -m pip install -r requirements.txt
python docs/verify_release.py
python docs/verify_manuscript_results.py
python modules/candidate_contacts/run_main.py --output outputs/contact_reproduction
```

The breast reconstruction uses the supplied root inputs in `data/breast/`. We deposit the 36 fitted forests from 18 region–identity cohorts across two count views. The full catalogue contains 2,448 programme tests. A separate biological validation replay and the R1 thinning replay use saved statistical inputs, orderings and graph snapshots.

The two displayed breast contacts are descriptive candidates. The formal CMI-E detector, collision signature and local refinement are evaluated in controlled simulations. The repository retains negative results, fit failures and missing comparisons. [Reproduction scope and commands](docs/reproduce.md)
