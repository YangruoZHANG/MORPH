# Figure 1 | Spatial programme display

We provide the exact highlighted programme renderer and cached inputs for the final Figure 1 layout. Panels A/B use the retained original crop. Panels C/D use archived directed paths, observed cells within 150 micrometres, fixed programme classes and a common coordinate scale. Supporting Figure S3 uses identical cell IDs and colour mapping by cohort across the four methods.

Install `requirements.txt`, create a `previews` directory, and run `python render_figure1.py` from this directory in a working copy. Figures are rendered using `source_data/` and `retained_AB/`. Arial is the intended typeface. The renderer does not refit a trajectory or re-estimate any programme. Paths with compatible plotting dimensions can reproduce the layout without access to the original analysis workspace.
