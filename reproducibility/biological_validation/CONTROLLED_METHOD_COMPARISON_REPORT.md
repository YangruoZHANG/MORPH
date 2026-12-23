# Controlled conditional ordering comparison

All three FULL offered fitting rosters were used: R0 2,599, R1 439, R2 8,298. Six cohort-by-feature jobs generated all four ordering labels. This is design A: existing memberships, source states and region/identity cohorts were supplied; design B whole-forest discovery was NOT_RUN. No claim of full multi-root recovery follows.

Four labels represent THREE distinct orders: CellRank-on-DPT and PAGA+DPT use exactly the same DPT. CellRank transition kernels were computed on R2, but its native GPCCA terminal layer timed out at 180 s in BOTH feature conditions. Its DPT ordering remains available; this is not a successful complete R2 CellRank fate analysis. Failures remain in native status.csv files. Palantir required enabling its standard JIT backend on R2; no mathematical parameter changed (NATIVE_EXECUTION_AMENDMENT.md). The first interrupted attempt and resumed execution are retained. Wall time/RSS are audit records, not an unqualified speed benchmark.

All methods receive identical state/member identities, original WholeCell count features, shared raw-cell Pearson-residual/member-mean PCA15 and fixed biological source per condition. MORPH additionally uses spatial candidates/count agreement, and R2 clinical stage admissibility; these information modalities differ. Nuclear evaluation expression is unchanged for every method. The exclusion condition removes all fourteen panel genes BEFORE depth/residual/PCA/graph fitting, in addition to original identity priors. It does not reselect roots or state memberships. Root and membership conditioning therefore remain an independence limitation. The other 43 programme scores overlap fitting features and are internal diagnostics, not held-out programmes.

## Actual held14 results, 500 μm physical blocks

| cohort | method | n_states | rho | partial_rho | partial_low | partial_high |
| --- | --- | --- | --- | --- | --- | --- |
| R0-b0 | MORPH | 2590 | 0.396807 | 0.388124 | 0.327484 | 0.436939 |
| R0-b0 | CellRank-on-DPT | 2590 | 0.415138 | 0.365257 | 0.298557 | 0.417899 |
| R0-b0 | PAGA+DPT | 2590 | 0.415138 | 0.365257 | 0.298557 | 0.417899 |
| R0-b0 | Palantir | 2590 | 0.440577 | 0.393598 | 0.324971 | 0.436011 |
| R1-b0 | MORPH | 428 | 0.381444 | 0.371097 | 0.280706 | 0.464024 |
| R1-b0 | CellRank-on-DPT | 428 | 0.574835 | 0.571129 | 0.482475 | 0.649328 |
| R1-b0 | PAGA+DPT | 428 | 0.574835 | 0.571129 | 0.482475 | 0.649328 |
| R1-b0 | Palantir | 428 | 0.525404 | 0.531704 | 0.449183 | 0.609032 |
| R2-b0 | MORPH | 8258 | 0.216387 | 0.145782 | 0.0866617 | 0.209046 |
| R2-b0 | CellRank-on-DPT | 8258 | 0.224033 | 0.0398165 | -0.0252995 | 0.108864 |
| R2-b0 | PAGA+DPT | 8258 | 0.224033 | 0.0398165 | -0.0252995 | 0.108864 |
| R2-b0 | Palantir | 8258 | 0.109624 | 0.095071 | 0.0136203 | 0.170126 |

## Paired partial-rank differences at all prespecified scales

| cohort | competitor | scale_um | delta_partial | partial_low | partial_high |
| --- | --- | --- | --- | --- | --- |
| R0-b0 | CellRank-on-DPT | 250 | 0.0228662 | -0.0091497 | 0.055022 |
| R0-b0 | PAGA+DPT | 250 | 0.0228662 | -0.0091497 | 0.055022 |
| R0-b0 | Palantir | 250 | -0.00547407 | -0.0405421 | 0.0270361 |
| R0-b0 | CellRank-on-DPT | 500 | 0.0228662 | -0.0183973 | 0.0644673 |
| R0-b0 | PAGA+DPT | 500 | 0.0228662 | -0.0183973 | 0.0644673 |
| R0-b0 | Palantir | 500 | -0.00547407 | -0.0474271 | 0.0377995 |
| R0-b0 | CellRank-on-DPT | 750 | 0.0228662 | -0.0210191 | 0.0672319 |
| R0-b0 | PAGA+DPT | 750 | 0.0228662 | -0.0210191 | 0.0672319 |
| R0-b0 | Palantir | 750 | -0.00547407 | -0.05358 | 0.0413041 |
| R1-b0 | CellRank-on-DPT | 250 | -0.200033 | -0.269107 | -0.138387 |
| R1-b0 | PAGA+DPT | 250 | -0.200033 | -0.269107 | -0.138387 |
| R1-b0 | Palantir | 250 | -0.160607 | -0.227617 | -0.0918558 |
| R1-b0 | CellRank-on-DPT | 500 | -0.200033 | -0.262527 | -0.136437 |
| R1-b0 | PAGA+DPT | 500 | -0.200033 | -0.262527 | -0.136437 |
| R1-b0 | Palantir | 500 | -0.160607 | -0.232325 | -0.0893211 |
| R1-b0 | CellRank-on-DPT | 750 | -0.200033 | -0.251609 | -0.13926 |
| R1-b0 | PAGA+DPT | 750 | -0.200033 | -0.251609 | -0.13926 |
| R1-b0 | Palantir | 750 | -0.160607 | -0.224259 | -0.0800763 |
| R2-b0 | CellRank-on-DPT | 250 | 0.105966 | 0.0541411 | 0.152947 |
| R2-b0 | PAGA+DPT | 250 | 0.105966 | 0.0541411 | 0.152947 |
| R2-b0 | Palantir | 250 | 0.0507111 | 0.00515228 | 0.0911847 |
| R2-b0 | CellRank-on-DPT | 500 | 0.105966 | 0.0409027 | 0.160732 |
| R2-b0 | PAGA+DPT | 500 | 0.105966 | 0.0409027 | 0.160732 |
| R2-b0 | Palantir | 500 | 0.0507111 | -0.00386455 | 0.109834 |
| R2-b0 | CellRank-on-DPT | 750 | 0.105966 | 0.0244529 | 0.171467 |
| R2-b0 | PAGA+DPT | 750 | 0.105966 | 0.0244529 | 0.171467 |
| R2-b0 | Palantir | 750 | 0.0507111 | -0.0268882 | 0.12403 |

Intervals use 500 identical physical-block draws per paired method comparison. They describe uncertainty within this one section, not population or donor generalization. 250/500/750 μm scales are all retained. The primary 500 μm display was specified in the protocol, not selected by rankings. No new seeds or parameters were added after seeing results. Across 25,704 planned gene/programme/condition/method/scale rows, 999 block-sign-flips and one joint BH correction were used; low-block and failed tests contribute p=1 to the family. Endpoint/shape bootstrap intervals and LODO classes are descriptive and not interchangeable with that hypothesis test.

R1 is worse than both distinct baselines after exclusion; this is retained. R0 has no clear held-out partial advantage. R2 has a positive adjusted difference against DPT but weaker absolute association, no clear primary-scale adjusted advantage over Palantir, and different spatial/clinical modalities. Therefore no consistent overall biological ordering superiority is established. Stronger internal correlation is not time/lineage accuracy. The old 1,201-state evaluation used unequal fits and remains exploratory; the present full-roster conditional comparison supersedes it only for this scoped ordering question, not the accepted visual forest.
