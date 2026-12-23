# Breast ligand–receptor contacts

`run_main.py` recomputes the displayed breast contacts from the shared inputs in `data/breast/` and the fixed cohort records here. Install the local requirements, then run `python modules/candidate_contacts/run_main.py --output outputs/contact_reproduction` from the repository root.

Expected outputs are 7,889 candidate contacts and two displayed records. Both describe observed ligand and receptor counts near the fixed trajectories. The ranking uses distance and normalized expression. Its score does not represent a multiple-testing adjusted probability.
