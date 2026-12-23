# Biological score definitions and provenance
All definitions below distinguish observations, grouping, normalization and statistical units. Historical results are retained under their actual definitions. S0–S3 are inferred-order quartiles, not experimental time.

## SCORE01 — Xenium state expression

**biological meaning**

measured expression of an observed-member metacell

**raw source**

original WholeCell H5AD and independently mapped Q20 nuclear molecule matrix; exact raw-row mapping

**raw unit**

raw cell RNA counts, NOT a patient or metacell count

**input matrix and dimensions**

167780×313 raw;99224 retained core cells;16985×99224 mean-member operator;16985×313 state expression

**grouping**

fixed original core cells, identity/stage/source-membership preserving units

**normalization**

separate positive-depth median over ALL167780 cells for each view; depth uses313 assay genes, not transcriptome CPM

**formula**

 L_c=\sum_{g=1}^{313} C_{cg};\ m_v=\mathrm{median}_{L_c>0}L_c;\ X_{ig}=\sum_c A_{ic}\log(1+m_v C_{cg}/\max(L_c,1))

**symbol definitions**

C=integer counts;v=WholeCell/Nuclear;A_ic=1/n_i for actual member c else0;i=state;g=gene

**weights and aggregation**

normalize and log EACH cell before equal member mean; no cell-count weighting between states

**zero and missing**

zero count gives0; zero depth denominator1; no absent genes imputed as biological zeros

**effective n**

R0 2599 states/18489 members;R1 439/1637;R2 8298/51471; entire core99224

**test**

none; deterministic aggregation

**multiple testing**

none

**actual code function**

previous run_audit.py::internal; scripts/consolidate_evidence.py::consolidate

**numerical example**

raw row18864, MMP2 count=5, depth=348, median=166 => ln1p=1.21937084; member weight=0.111111111; mean=0.825177875

**final table or figure**

EXPRESSION_NORMALIZATION_CONSTANTS.csv;RAW_TO_STATE_NUMERICAL_EXAMPLES.csv;MainA B

**supported conclusion**

within-section measured expression; not lineage accuracy


## SCORE02 — Frozen order and rank quartiles

**biological meaning**

inferred relative order conditional on supplied roots/cohort

**raw source**

unchanged frozen FULL_STATE_NODES.csv/EDGES.csv

**raw unit**

metacell state, not experimental time

**input matrix and dimensions**

2599/439/8298 rows; accepted tau unchanged

**grouping**

R0 stromal, R1 B-cell and R2 malignant epithelial are region–identity cohorts, not three patients

**normalization**

tau=-log source-hitting potential;alpha=.97; original direction unchanged

**formula**

\tau_i=-\log h_i;\ r_i=(\mathrm{midrank}(\tau_i)-1)/(N-1);\ S_i=\min(\lfloor4r_i\rfloor,3)

**symbol definitions**

h=discounted source-hitting potential;r=within-cohort rank;S=0..3;N=cohort states

**weights and aggregation**

equal states, no response-informed orientation

**zero and missing**

tied tau use midranks; roots retained; disconnected refits have missing order and reported coverage

**effective n**

one section;N each cohort, notN independent biological replicates

**test**

none

**multiple testing**

none

**actual code function**

frozen constructors/fit_cohort; common.py::quartiles

**numerical example**

S0 lowest rank quarter, S3 highest; exact per-state assignments supplied

**final table or figure**

audit/03_internal_quartile_expression.csv;MainA A-B

**supported conclusion**

early/late within inferred order; not observed lineage/time


## SCORE03 — Quartile means and standardized endpoint

**biological meaning**

direction and relative magnitude of early-to-late expression change

**raw source**

unchanged Nuclear/WholeCell state expression and actual rank groups

**raw unit**

state expression

**input matrix and dimensions**

N×313 expression, four means per gene

**grouping**

frozen S0–S3; new controlled fits use their own ranks on shared rows

**normalization**

state expression above; standardization over four means only

**formula**

\mu_{sg}=|I_s|^{-1}\sum_{i\in I_s}X_{ig};\ d_g=\mu_{3g}-\mu_{0g};\ a_g=d_g/\sqrt{\frac14\sum_{s=0}^3(\mu_{sg}-\bar\mu_g)^2}

**symbol definitions**

I_s=states in quartile;bar mu=mean of four mu;SD uses ddof0

**weights and aggregation**

equal state weight; four group means equal weight inSD

**zero and missing**

zero four-mean SD => NA, not0; raw zero difference retained

**effective n**

four aggregate means/gene; true state counts in table

**test**

descriptive spatial block intervals; no iid-state t test

**multiple testing**

none for purely descriptive endpoint

**actual code function**

run_audit.py::internal; analyse_dynamics.py::descriptives

**numerical example**

R0 MMP2 endpoint+0.2439545;R0 MMP1−0.00373032 in prior actual effects

**final table or figure**

audit/internal_gene_effects.csv;controlled feature_metrics.csv;MainA E

**supported conclusion**

expression change; not developmental transition probability


## SCORE04 — Fixed-panel programme Spearman and partial Spearman

**biological meaning**

rank association of measured marker programme with inferred order

**raw source**

Nuclear state expression, fixed4/6/4 genes, measured covariates

**raw unit**

state

**input matrix and dimensions**

N×4/6/4 marker matrix;N×5 covariates

**grouping**

within one fixed cohort and shared evaluation roster per controlled condition

**normalization**

gene z across that roster; existing original43 scores instead use their ORIGINAL global state z definition

**formula**

P_i=|G|^{-1}\sum_{g\in G}(X_{ig}-\bar X_g)/\sigma_g;\rho=\mathrm{corr}(\mathrm{rank}\tau,\mathrm{rank}P);\rho_{partial}=\mathrm{corr}(M_D\mathrm{rank}\tau,M_D\mathrm{rank}P)

**symbol definitions**

G=fixed panel;D=intercept plus ranked non-target nuclear depth, mean log1p nucleus area,log1p member count,x,y;M_D=I-D D^+

**weights and aggregation**

equal marker weights; average MEMBER log-depth/area before state covariates

**zero and missing**

constant/fully residualized variable => NA; no response-dependent sign flip

**effective n**

N2599,439,8298 states; covariates do not create patient replication

**test**

frozen descriptive values no independent p; new held14 block-sign-flip999 with500block CI

**multiple testing**

new joint BH25704 planned tests; archived gene-disjoint BY/BH families retain original labels

**actual code function**

technical_sensitivity.py::main; controlled_score.py::residual/score

**numerical example**

cohort  n_states  rho_unadjusted  rho_partial_frozen_order                                           covariates  gene_disjoint_refit                                            status
 R0-b0      2599        0.434330                  0.442175 non-target nuclear depth;nucleus area;state mass;x;y                False EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE
 R1-b0       439        0.452535                  0.469837 non-target nuclear depth;nucleus area;state mass;x;y                False EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE
 R2-b0      8298        0.375923                  0.345228 non-target nuclear depth;nucleus area;state mass;x;y                False EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE

**final table or figure**

audit/technical_covariate_sensitivity.csv;controlled_panel_associations.csv;MainA C

**supported conclusion**

within-section association; adjusting covariates alone is NOT target-excluded refitting


## SCORE05 — External direction concordance and across-gene Spearman

**biological meaning**

whether fixed genes change in the same direction; whether their effect ordering agrees

**raw source**

paired B-cell series,WI38 stimulus and pathology references; no trajectory values invented

**raw unit**

gene effect, with patient/experiment/library as reference repeat

**input matrix and dimensions**

4/6/4 matched genes, plus separate all-measured intersection

**grouping**

pre-existing fixed genes; exact alias mapping; actual source endpoints

**normalization**

MORPH a_g above; source-specific normalized effect b_g below

**formula**

V=\{g:a_g,b_g\ finite,\ a_gb_g\ne0\};\ K=\sum_{g\in V}1[\mathrm{sgn}a_g=\mathrm{sgn}b_g];\ C=K/|V|;\rho_G=\mathrm{Spearman}_{g\in V}(a_g,b_g)

**symbol definitions**

V=evaluable genes;K=matching signs;rho_G has n genes, NOT n states

**weights and aggregation**

fixed gene panel; no favourable sign filter; broad intersection distinct denominator

**zero and missing**

historical scorer excludes finite zero effects; later common broad scorer keeps zero MORPH effects as disagreement; NEVER pool these denominator policies

**effective n**

R1 nGenes6, endpoint donors2/experiments3;R0 nGenes4/onecellline;R2 nGenes4

**test**

paired-source resampling DESCRIPTIVE intervals for tinyB series, not population accuracy CI

**multiple testing**

no new hypothesis p for fixed-panel concordance; exhaustive sign-flip mean50% not discriminatory control

**actual code function**

score_bulk.py::score; score_ecm.py::run; malignant_followup.py::analyze; alias_correction.py

**numerical example**

GSE2190116/6,rho.3142857;GSE194123 legacy5/5,rho.8 vs corrected6/6,rho.4857143

**final table or figure**

audit/05_gene_level_direction_concordance.csv;GSE194123_alias_corrected_summary.csv;MainA D-E

**supported conclusion**

external programme direction consistency, not lineage recovery


## SCORE06 — B-cell reference effect

**biological meaning**

source-specific normalized late–early response

**raw source**

GSE219011 submitter VST22libraries;GSE194123 log1p submitter RPKM9samples

**raw unit**

patient/experiment×stage mean expression

**input matrix and dimensions**

all available subject-stage profiles;22/9 libraries

**grouping**

actual earliest/latest observed times; only sources with BOTH endpoints

**normalization**

VST unchanged for219011;ln1p RPKM for194123; duplicate symbols median

**formula**

b_{dg}=(Y_{d,late,g}-Y_{d,early,g})/s_g;\ b_g=D^{-1}\sum_{d=1}^D b_{dg};\ s_g=SD_{ddof0}\{Y_{d,t,g}:all\ observed\ subject\!\! -\!\!stage\ pairs\}

**symbol definitions**

Y=mean within subject and actual stage;s_g is GLOBAL across the observed subject-stage trajectory, NOT per-donor SD;D=paired sources

**weights and aggregation**

equal paired sources; technical samples collapsed before subject aggregation

**zero and missing**

zeroSD =>NA; unpaired endpoints excluded before gene scoring;FAM46C=TENT5C exactverifiedalias

**effective n**

219011 endpoint donorsA,C=2;194123 paired experiment IDs=3

**test**

2000 source bootstrap describes limited sources; LODO tables retained

**multiple testing**

none new

**actual code function**

validation/external_biology/score_bulk.py::score;normalize_temporal.py

**numerical example**

TENT5C was present asFAM46C; correction changes gene denominator, not panel definition

**final table or figure**

retained donor/experiment inputs and subject effects;MainA E

**supported conclusion**

paired reference endpoint effect only


## SCORE07 — WI38 stimulus effect

**biological meaning**

TGFbeta vs control within each exposure time

**raw source**

GSE110021 voom annotated source with4 lanes/library

**raw unit**

library;one WI38cellline

**input matrix and dimensions**

48 lane columns ->12libraries;3control+3treated per time

**grouping**

D1 andD20 separately, not D20−D1

**normalization**

author voom scale; average4technical lanes perlibrary

**formula**

b_g=(\bar Y_{TGF\beta,g}-\bar Y_{control,g})/SD_{ddof0}(Y_{TGF\beta,1:3,g},Y_{control,1:3,g})

**symbol definitions**

Y=voom lane-averaged library expression

**weights and aggregation**

equal libraries; lane repeats not biological repeats

**zero and missing**

zero pooledSD/zeroeffects excluded under historical fixed-panel rule

**effective n**

3+3 libraries each of2times,onecellline

**test**

independent within-arm library bootstrap2000; not paired donor test

**multiple testing**

none new

**actual code function**

score_ecm.py::run

**numerical example**

both D1 andD20 originalR0 match2/4

**final table or figure**

audit/08_three_trajectory_summary.csv;MainA D

**supported conclusion**

stimulus contrast in lung fibroblast line, not breast lineage


## SCORE08 — R2 pathology-label effect versus true pseudotime endpoint

**biological meaning**

two explicitly different estimands

**raw source**

GSE66301/41227/59246/3893; frozen R2 published labels and tau

**raw unit**

patient/sample or metacell respectively

**input matrix and dimensions**

66301sixpairs;41227 11+11;59246 45+56;3893ninepairs

**grouping**

source author DCIS/IDC labels; original MORPH clinical-label groups versus separate rank quartiles

**normalization**

original sample expression transformations/platform mapping retained;source effects standardized by allsamplegeneSD

**formula**

d_{clinical,g}=\bar X_{invasive,g}-\bar X_{DCIS,g}\ne d_{tau,g}=\mu_{3g}-\mu_{0g};\ b_g=mean_{pairs}(IDC-DCIS)\ or\ mean_{IDC}-mean_{DCIS}

**symbol definitions**

pair only when author patient pairing exists; standardize source by relevant full expressionSD

**weights and aggregation**

equal patient contrasts ifpaired; equal samples in arms ifunpaired

**zero and missing**

unmapped/ambiguous probes/missing genes NA; all subtypes and all negative results retained

**effective n**

n pairs6/9 or arms11+11,45+56;Xenium8298states

**test**

existing paired patient or independent-arm bootstrap; never pair unpaired samples

**multiple testing**

no new re-selection ofsubtypes

**actual code function**

malignant_followup.py::contrasts/analyze; supplemental_diagnostics.py::main

**numerical example**

clinical concordances2/4,1/4,2/4,1/4; frozen tau1/4,0/4,1/4,0/4 in same dataset order

**final table or figure**

audit/R2_supplemental_frozen_quartile_summary.csv;retained original dataset_programme_summary.csv;MainA D

**supported conclusion**

pathology-associated expression consistency; NOT DCIS-to-IDC ancestry accuracy


## SCORE09 — GSE242330 stage pseudobulk six-gene programme score

**biological meaning**

stage-resolved secretory expression in author-labelled four-stage in-vitro reference

**raw source**

cached original RSEC_ReadsPerCell CSV and SampleTag workbook

**raw unit**

author RSEC read counts pooled within stage, not a cell-normalized average

**input matrix and dimensions**

two GSM profiles;30322/30432assayfeatures;48 marker×stage records

**grouping**

SampleTag author MBC/prePB/PB/PC labels;memoryB,preplasmablast,plasmablast,plasmacell;profile is GSM/library replicate,distinct donors UNVERIFIED

**normalization**

stage pooled gene reads divided by stage pooled TOTAL ALL-assay reads;CPM thenln1p

**formula**

C_{rsg}=\sum_{c:tag(c)=s}C_{rcg};\ L_{rs}=\sum_{all\ assay\ genes\ j}C_{rsj};\ P_{rs}=\frac16\sum_{g\in G}\log(1+10^6 C_{rsg}/L_{rs})

**symbol definitions**

r=profile1/2;s=MBC/prePB/PB/PC;G=fixedsix;L is whole-assay pseudobulk denominator

**weights and aggregation**

equal six genes AFTER stage pooling;implicit raw-library-weighted cells;NOT mean-celllogCPM

**zero and missing**

true zero marker reads contributes0; missingmarker/zerolibrary not imputed; exactTENT5C/FAM46C mapping

**effective n**

4stages/profile;nCells inall8rows;profiles not assumedindependentdonors

**test**

four-stage exact two-sided24permutations; rho=tau=1 gives2/24=.083333

**multiple testing**

stage inference not eight independentpatients; empiricalbackgroundonlyexploratory

**actual code function**

run_audit.py::gse242330;external_transfer.py::get_tags/aggregate

**numerical example**

|   replicate | GSM        | stage   |   stage_index | gene     | assay_symbol   |   pooled_count |   total_all_assay_count |   ln1p_CPM |   programme_contribution |   n_cells |   n_assay_features |       CPM |
|------------:|:-----------|:--------|--------------:|:---------|:---------------|---------------:|------------------------:|-----------:|-------------------------:|----------:|-------------------:|----------:|
|           1 | GSM7758185 | MBC     |             0 | MZB1     | MZB1           |              8 |                  758877 |    2.44598 |                 0.407664 |       159 |              30322 |  10.5419  |
|           1 | GSM7758185 | MBC     |             0 | PRDM1    | PRDM1          |              4 |                  758877 |    1.83593 |                 0.305988 |       159 |              30322 |   5.27095 |
|           1 | GSM7758185 | MBC     |             0 | TNFRSF17 | TNFRSF17       |              0 |                  758877 |    0       |                 0        |       159 |              30322 |   0       |
|           1 | GSM7758185 | MBC     |             0 | DERL3    | DERL3          |              8 |                  758877 |    2.44598 |                 0.407664 |       159 |              30322 |  10.5419  |
|           1 | GSM7758185 | MBC     |             0 | SLAMF7   | SLAMF7         |            285 |                  758877 |    5.93106 |                 0.988511 |       159 |              30322 | 375.555   |
|           1 | GSM7758185 | MBC     |             0 | TENT5C   | FAM46C         |             78 |                  758877 |    4.64231 |                 0.773718 |       159 |              30322 | 102.783   |

|   replicate | GSM        | stage   |   stage_index |   n_cells |   programme_score |   adjacent_difference |   PC_minus_MBC |   spearman |   kendall |   exact_two_sided_p | independent_donor   | score_definition                                                            |
|------------:|:-----------|:--------|--------------:|----------:|------------------:|----------------------:|---------------:|-----------:|----------:|--------------------:|:--------------------|:----------------------------------------------------------------------------|
|           1 | GSM7758185 | MBC     |             0 |       159 |           2.88354 |            nan        |        3.68051 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           1 | GSM7758185 | prePB   |             1 |      1606 |           4.37369 |              1.49014  |        3.68051 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           1 | GSM7758185 | PB      |             2 |      1087 |           6.16833 |              1.79465  |        3.68051 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           1 | GSM7758185 | PC      |             3 |      1105 |           6.56405 |              0.395721 |        3.68051 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           2 | GSM7758186 | MBC     |             0 |      1126 |           3.58522 |            nan        |        3.06598 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           2 | GSM7758186 | prePB   |             1 |      1962 |           4.97492 |              1.3897   |        3.06598 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           2 | GSM7758186 | PB      |             2 |      1402 |           6.06061 |              1.08568  |        3.06598 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |
|           2 | GSM7758186 | PC      |             3 |      1381 |           6.6512  |              0.590593 |        3.06598 |          1 |         1 |           0.0833333 | UNVERIFIED          | mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator |

**final table or figure**

GSE242330_COUNTS_TO_SCORE_ALL48_ROWS.csv;MainA F

**supported conclusion**

increasing author-stage programme, not MORPH pseudotime-versus-real-time accuracy


## SCORE10 — Stage adjacent/end-to-end differences;LOO;background

**biological meaning**

completeness and sensitivity of stage pattern

**raw source**

same actual eight stage scores and full-assay matched backgrounds

**raw unit**

stage aggregates and gene sets

**input matrix and dimensions**

8stage scores;12gene-removal trajectories;10000 attemptedsets,58accepted

**grouping**

all6LOO perprofile;all attempts retained;fixed seed/matching before results

**normalization**

same pseudobulk logCPM;remove response gene only forLOO

**formula**

\Delta_{adj,s}=P_{s+1}-P_s;\Delta_{end}=P_{PC}-P_{MBC};\ p_{exact}=\#\{|\rho_{permuted}|\ge|\rho_{obs}|\}/24;\ p_{bg}=(1+\#\{\Delta_{bg}\ge\Delta_G\})/(1+58)

**symbol definitions**

permutation unit=4aggregate stage labels;LOO is panel-score sensitivity not core refit;bg matched on detection/intensity/correlation

**weights and aggregation**

same six genes/one removed inturn;background100nearest candidates withfixed matching checks

**zero and missing**

rejected sets retained;no favourable sample selection;degenerate58 controls not general populationnull

**effective n**

12/12 strictly increasing LOO;58sets from10000 attempts;4stages nothugecellN

**test**

LOO descriptive;matched empirical1/59=.016949 not independent confirmatorysignificance

**multiple testing**

no posthoc bestbackground selection

**actual code function**

gse242330_background.py;run_audit.py::gse242330

**numerical example**

PC−MBC3.6805086771 and3.0659783580;all8 exactscores inworkedtable

**final table or figure**

audit/gse242330_gene_sensitivity.csv;matched_background_all_attempts.csv;Supp

**supported conclusion**

fixed panel pattern robustness;not lineage ormethod superiority


## SCORE11 — Structural partition and branch functional difference

**biological meaning**

topology-defined internal functional heterogeneity

**raw source**

frozen parent-childedges and original43 Nuclear scores

**raw unit**

disjoint structural subtree;paired physical block

**input matrix and dimensions**

R0 24branches1450states;R2 72branches4508states;trunk1149/3790 countedonce

**grouping**

topology-only min50states,10leaves,10endpointstates,8path edges;40/75sensitivity

**normalization**

original programme scores unchanged;branchvsOTHEReligiblebranches,not trunk

**formula**

retain eligible terminal descendant subtrees; within block b: D_b=mean(P_branch,b)−mean(P_otherbranches,b)

**symbol definitions**

b=physical floor(x/s),floor(y/s);s=250,500,750um;P=original measured programme score

**weights and aggregation**

equal state inside branch/block;equal paired blocks in test;shared trunk not repeated

**zero and missing**

<8 paired blocks=>INSUFFICIENT_BLOCKS,not0effect/success;no biological branchlabels invented

**effective n**

R0 21/24testable500um,9withanyqhit;R2 56/72testable,18hits;96branchesaltogether

**test**

one-sided paired-block t inbothdirections;500 descriptive blockCI

**multiple testing**

jointBH24768tests allbranches×43×3scales×2signs

**actual code function**

extract_branches.py::extract/main;branch_function.py::main

**numerical example**

9/21 and18/56 at500um;not9/24 or18/72testable proportions

**final table or figure**

followup/STRUCTURAL_BRANCH_VALIDATION.csv;branch_programme_tests.csv;MainB A-C

**supported conclusion**

internal structural functional heterogeneity;NOT validated biological lineages/refit stability


## SCORE12 — Intermediate peak, dynamic class and competitive enrichment

**biological meaning**

interior expression changes missed byendpointonly

**raw source**

all313genes,original43scores, GO2023/Reactome2022 intersected to313genes

**raw unit**

state;paired spatial block for testing

**input matrix and dimensions**

313genesbothviews+43Nuclearprogrammes;4quartilemeans/20rankbins

**grouping**

fixed original order;tol=.1fourmeanrange;monotonic before transient peak/trough

**normalization**

gene-block contrasts divided by max(cohortSD,.05);measured-set mean minus complementary measured-gene mean

**formula**

\Delta_{peak}=\max(\mu_1,\mu_2)-\max(\mu_0,\mu_3);\ T_{bj}=(mean_{mid,b}X_j-mean_{ends,b}X_j)/\max(SD_j,.05);\ Q_{bG}=mean_{j\in G}T_{bj}-mean_{j\notin G}T_{bj}

**symbol definitions**

mid=pooledS1/S2;ends=pooledS0/S3;adjacent contrastsalsoexported;G=measuredsubset ofterm

**weights and aggregation**

equalstateswithinblockgroup;equalgenesinset/complement;equalpairedblocks

**zero and missing**

constantfeatureflat;atleast3measuredgenes<=80%background;insufficientblockNA;allterm labels retained

**effective n**

3scales×2cohorts×4contrasts×837terms×2directions=40176planned;>=8pairedblocks

**test**

one-sided blockt bothsigns;500spatialbootstrap forpeak/class;LODO

**multiple testing**

jointBH40176;historicalenrichment separatefamily

**actual code function**

analyse_dynamics.py::classify/contrasts/uncertainty/main

**numerical example**

| term                        |   n_measured_genes |   n_paired_blocks |   competitive_effect |           p |   q_global | measured_genes                          |
|:----------------------------|-------------------:|------------------:|---------------------:|------------:|-----------:|:----------------------------------------|
| Hallmark_2020::Adipogenesis |                  7 |                97 |            0.0481959 | 0.000732048 |  0.0321781 | ADIPOQ;CAVIN2;LEP;LPL;MYLK;PPARG;SLC5A6 |
| Hallmark_2020::p53 Pathway  |                  6 |                97 |            0.079686  | 0.000231072 |  0.016081  | CLCA2;LDHB;LIF;MDM2;S100A4;TRAF4        |

**final table or figure**

followup/NEW_INTERMEDIATE_COMPETITIVE_ENRICHMENT.csv;MainB D-E

**supported conclusion**

limited measured-gene internal enrichment;not wholepathway activation or independently confirmed intermediatecellstate


## SCORE13 — CAF recognition AUROC/AUPRC and unordered contrast

**biological meaning**

fixed panel recognition of authorCAF functional labels

**raw source**

GSE176078 official counts+exactbarcodes+authorpatient/state labels

**raw unit**

cellscore,patientindependentreferenceunit

**input matrix and dimensions**

29733×100064raw;6573CAFs;18/26patientsevaluable5836binarycells

**grouping**

myCAF s4/s5positive;MSC/iCAF s1/s2negative;s3excludedbinaryonly

**normalization**

ln1p(1e4gene/alllibrarycounts);training-otherpatient genez;equal fixed4markers

**formula**

s_i=mean_{g\in G}(Y_{ig}-\bar Y_{train,g})/SD_{train,g};\macro AUC=mean_{eligible\ patient\ d}AUC_d

**symbol definitions**

Y=full-librarylogCPM10k;patienttestnotintraining;AUPRC usesactualpositiveprevalence

**weights and aggregation**

equalpatients;no coefficientlearning orscoreinversion;no target-label filtering

**zero and missing**

>=20cells/class/patient;othersNA;all normal epithelialexcludedfromcancerlabels

**effective n**

18evaluablepatients;not5836independentpatients;positiveprevalence.518

**test**

1000patientbootstrap descriptiveinterval;no celliidp

**multiple testing**

all43secondaryprogrammesretained;no bestpanelclaim

**actual code function**

score_atlas.py::main

**numerical example**

AUC.560311[.508234,.609994];AUPRC.572319;unorderedcontrast2/4,rho−.4

**final table or figure**

followup/NEW_EXTERNAL_REFERENCE_RESULTS.csv;Supp

**supported conclusion**

reference functional recognition;scoredoesnot useMORPHorder andcannotmeasureMORPHaccuracy


## SCORE14 — Controlled method association/difference/coverage

**biological meaning**

conditional comparison under same fit roster andfeatures;modalities disclosed

**raw source**

newfrozenMORPHgeometry/fit andnativeDPT/CellRank/PAGA/Palantir

**raw unit**

state;physicalblock;notpatient

**input matrix and dimensions**

offered2599/439/8298;sharedcoveredrowspercondition;all313+43+fixedpanel

**grouping**

allfullstates;fullfeatures vs actualheld14+identity27 exclusion;fixedsource

**normalization**

sharedrawcellPearson/PCA15;Nuclearevaluationunchanged;nativegraph/kernel allowed

**formula**

coverage=finite_root_covered/offered;\Deltaho=ho_{MORPH}-ho_{competitor};paired draws useidenticalblock resamples

**symbol definitions**

featuresheldoutbeforedepth/PCA/graphs;DPTlabels shareonerank;most43programmesnotheldout

**weights and aggregation**

same evaluationstate/genereponseweights;no spatialinputforcedonnonspatialmethods

**zero and missing**

nativefailuresanddisconnectedstatesretained;missingrank=>incompletecomparison;GPCCAfailureseparate

**effective n**

singleprelockedalgorithmseed;fullcohortsnotnewpatients

**test**

500pairedblockCIs;999sign-flip residualblockproducts

**multiple testing**

BH25704plannedfeatureassociationtests;fullfeaturepvaluesdescriptiveduetocircularity

**actual code function**

scripts/controlled_fit.py::job;controlled_score.py::score/main

**numerical example**

actualnewjob-specificnumbers inCONTROLLED_METHOD_COMPARISON_RESULTS.csv;neverrelabelhistorical.444/.567asnew

**final table or figure**

controlled_panel_associations.csv;controlled_paired_panel_differences.csv;Suppcontrolled

**supported conclusion**

conditional expression association/dynamicstability,notautonomousroots/lineages;runtime notunqualifiedspeedclaim
