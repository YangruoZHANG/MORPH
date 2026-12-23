## Biological programmes in the accepted forest

Frozen-order programme Spearman correlations were 0.434330 (R0), 0.452535 (R1) and 0.375923 (R2); corresponding five-covariate partial correlations were 0.442175, 0.469837 and 0.345228. These are internal associations, not held-out refits or lineage accuracy.

For B cells, GSE219011 showed matching endpoint directions for 6/6 fixed genes (across-gene rho=0.314286; two endpoint-paired donors), while alias-corrected GSE194123 showed 6/6 (rho=0.485714; three paired experiments). The original alias-incomplete result, 5/5 and rho=0.8, remains in the archive and is not a separate replication. Broad measured-intersection agreement was 152/227 and, after alias repair, 166/261; the earlier GSE194123 value was 165/260. Separate four-method common-denominator analyses use different explicitly retained universes.

The six-marker GSE242330 score increased MBC→prePB→PB→PC in both profiles. The eight observed scores were:

| replicate | stage | n_cells | programme_score |
| --- | --- | --- | --- |
| 1 | MBC | 159 | 2.88354 |
| 1 | prePB | 1606 | 4.37369 |
| 1 | PB | 1087 | 6.16833 |
| 1 | PC | 1105 | 6.56405 |
| 2 | MBC | 1126 | 3.58522 |
| 2 | prePB | 1962 | 4.97492 |
| 2 | PB | 1402 | 6.06061 |
| 2 | PC | 1381 | 6.6512 |

PC−MBC differences were 3.680509 and 3.065978. Each profile had Spearman rho=1 and Kendall tau=1 and matched all six stage-pair directions, but the exact two-sided four-stage permutation p value was 0.083333. All 12 response-only leave-one-marker-out profiles remained strictly increasing. Only 58 of 10,000 attempted background sets satisfied the fixed matching constraints; the plus-one exploratory fraction was 1/59. These observations support secretory-state interpretation without establishing significant true-time recovery. GSE219011 and GSE242330 share a source publication; donor independence was not established.

Stromal external agreement remained modest: WI-38 TGF-beta-minus-control contrasts at days 1 and 20 each matched 2/4 directions. The tissue-matched atlas contained 6,573 CAFs; 18 of 26 patients met the main evaluation criteria. The fixed ECM panel gave macro-AUROC 0.560311 (patient bootstrap interval 0.508234–0.609994) and macro-AUPRC 0.572319 for unordered author CAF labels; mean positive prevalence was 0.518181. Patient-mean myCAF-versus-MSC/iCAF effects matched 2/4 frozen endpoint directions with across-gene rho=-0.4. Tissue matching did not establish stronger temporal agreement, and the atlas score is not a measure of MORPH ordering accuracy.

For malignant epithelium, the original clinical-group comparisons against GSE66301, GSE41227, GSE59246 and GSE3893 matched respectively 2/4, 1/4, 2/4 and 1/4 directions. The distinct frozen-pseudotime S3−S0 comparisons matched 1/4, 0/4, 1/4 and 0/4. All subtype analyses were retained. The specimen was ER+/HER2+/PR−, but PAM50 was not verified; the favourable Luminal B subgroup was therefore not selected as the primary reference. GSE176078 supplied 24,489 author-labelled cancer epithelial cells from 20 patients for unordered expression comparison, without ordered metabolic ground truth. GSE195861 remained NOT_RUN because original barcode-level malignant annotations were not obtainable; a later metadata table lacked cell identifiers sufficient for linkage.

Topology-derived structural subtrees comprised 24 R0 branches (1,450 states; 1,149 trunk/residual states) and 72 R2 branches (4,508 states; 3,790 trunk/residual). At 500 micrometres, 21 and 56 branches were testable, and 9/21 and 18/56 had at least one corrected programme difference. These are internal functional associations of structural branches, not validated biological lineages. MMP1, MMP2 and SQLE displayed internal intermediate peaks, but spatial-block peak intervals crossed zero; SCD was nonmonotonic and still maximal in S3. At the programme level, measured Adipogenesis (seven genes) and p53 (six genes) contrasts showed competitive intermediate enrichment, with effects 0.048196 and 0.079686 and global q=0.032178 and 0.016081, respectively. This evidence does not establish activation of complete unmeasured pathways.

## Controlled comparison is mixed rather than uniformly favourable

All six same-roster refits produced the four named ordering outputs, with three distinct orders. Held14 common coverage was 2,590/2,599, 428/439 and 8,258/8,298. At 500 micrometres the results were:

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

R1 MORPH partial rho was below DPT and Palantir, with paired differences -0.200033 (interval -0.262527 to -0.136437) and -0.160607 (-0.232325 to -0.089321). R0 showed no clear excluded-marker partial advantage. R2 showed a positive adjusted difference relative to DPT, 0.105966 (0.040903–0.160732), but its absolute partial rho was 0.145782 and its difference from Palantir, 0.050711 (-0.003865–0.109834), was inconclusive at the primary scale. All three block scales and negative results are retained. R2 CellRank GPCCA terminal inference timed out in both conditions; its shared DPT order and kernel were available, but terminal-layer success is not claimed. These findings do not support uniform superiority in functional ordering or lineage reconstruction.
