# R1 B-cell robustness

We use a fixed six-gene secretory panel for the withheld-gene response. This analysis is separate from the fourteen-gene controlled comparison. The observed whole-cell and nuclear four-method intersections have 429 and 384 states. The historical MORPH-only fits have different denominators.

Install `requirements.txt`. In a working copy, run `python score.py` to replay the saved score, spatial block intervals and eight-seed thinning comparison. To refit all seeds from the supplied count and state inputs, move the saved `fits/` directory in the working copy and run `python refit.py --mode all`, followed by `python score.py`. The original seed roster, held-out genes and thresholds are in `LOCKED_PROTOCOL.json`.
