"""Assemble final, bounded claims from existing results; no new model fits."""
from pathlib import Path
import sys,json,hashlib,shutil,platform,importlib.metadata as im
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];R=O.parents[1]
A=R/'outputs/biological_consistency_comprehensive_audit_20261125';T=R/'outputs/biological_validation_targeted_followup_20261126';B=R/'outputs/biological_reference_validation_20261121'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,text): (O/name).write_text(text.strip()+'\n',encoding='utf-8')
def table(d):
 cols=list(d.columns);rows=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
 for _,r in d.iterrows():rows.append('| '+' | '.join(f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v) for v in r)+' |')
 return '\n'.join(rows)
def copy(p,q):q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)

def inputs():
 d=O/'reproducibility/project_dependencies';dest=d/'frozen_source/algorithm';snapshot=R/'SUBMISSION_FINAL/outputs/NicheForest_state_forests_v70_FROZEN_20261025/algorithm';index=[]
 for p in snapshot.rglob('*.py'):
  q=dest/p.relative_to(snapshot);copy(p,q);index.append(dict(source=str(p.relative_to(R)),packaged=str(q.relative_to(O)),sha256=sha(p),role='unaltered historical algorithm dependency; filename preserved for import/provenance'))
 for p in (R/'validation/external_biology').glob('*.py'):copy(p,d/'external_biology'/p.name)
 for p in T.glob('*.py'):copy(p,d/'followup_code'/p.name)
 copy(T/'PROTOCOL_LOCK.json',d/'followup_code/PROTOCOL_LOCK.json')
 copy(B/'data/state_expression_Nuclear.npz',d/'base/data/state_expression_Nuclear.npz')
 copy(B/'malignant_followup/dataset_programme_summary.csv',d/'base/malignant_followup/dataset_programme_summary.csv')
 copy(T/'statistical_inputs/definitions/ALL_UNIT_43_PROGRAM_SCORES.csv',d/'followup_code/statistical_inputs/definitions/ALL_UNIT_43_PROGRAM_SCORES.csv')
 for c in ['R0-b0','R1-b0','R2-b0']:
  inv=pd.read_csv(A/'01_trajectory_inventory.csv').set_index('cohort');p=R/inv.loc[c,'source'];copy(p,O/f'reproducibility/controlled_inputs/{c}/frozen_nodes.csv');copy(p.with_name('FULL_STATE_EDGES.csv'),O/f'reproducibility/controlled_inputs/{c}/frozen_edges.csv')
 pd.DataFrame(index).to_csv(O/'reproducibility/FROZEN_SOURCE_COPY_MANIFEST.csv',index=False)
 versions={x:im.version(x) for x in ['numpy','pandas','scipy','anndata','scanpy','cellrank','palantir','numba','pynndescent','scikit-learn','matplotlib','Pillow','tifffile','igraph','leidenalg','psutil']}
 write('reproducibility/PACKAGE_VERSIONS.json',json.dumps(dict(python=sys.version,platform=platform.platform(),packages=versions),indent=2))
 write('reproducibility/requirements.txt','\n'.join(k+'=='+v for k,v in versions.items()))
 # Only newly authored drivers gain fallback paths; frozen scientific source remains byte-identical.
 for name in ['controlled_fit.py','controlled_score.py','final_figures.py']:
  p=O/'scripts'/name;s=p.read_text(encoding='utf-8')
  if '# PORTABLE_FALLBACK' in s:continue
  if name=='controlled_fit.py':needle="sys.path.insert(0,str(R/'validation/external_biology'))";replacement="""# PORTABLE_FALLBACK: only import/data locations change, not any scientific parameter.
if not SNAP.exists():SNAP=O/'reproducibility/project_dependencies/frozen_source'
sys.path.insert(0,str(O/'reproducibility/project_dependencies/external_biology'))
"""+needle
  elif name=='controlled_score.py':needle="sys.path.insert(0,str(OLD))";replacement="""# PORTABLE_FALLBACK
if not A.exists():A=O/'final_statistics/audit'
if not OLD.exists():OLD=O/'reproducibility/project_dependencies/followup_code'
if not B.exists():B=O/'reproducibility/project_dependencies/base'
sys.path.insert(0,str(O/'reproducibility/project_dependencies/external_biology'))
"""+needle
  else:needle="os.environ['MPLCONFIGDIR']";replacement="""# PORTABLE_FALLBACK
if not A.exists():A=O/'final_statistics/audit'
if not T.exists():T=O/'final_statistics/followup'
if not B.exists():B=O/'reproducibility/project_dependencies/base'
os.environ['MPLCONFIGDIR']"""
  assert needle in s;s=s.replace(needle,replacement,1)
  if name=='final_figures.py':
   s=s.replace("font_manager.fontManager.addfont('C:/Windows/Fonts/arial.ttf')","if Path('C:/Windows/Fonts/arial.ttf').exists():font_manager.fontManager.addfont('C:/Windows/Fonts/arial.ttf')")
   s=s.replace("n=pd.read_csv(R/inv.set_index('cohort').loc[c,'source']);", "npth=R/inv.set_index('cohort').loc[c,'source'];npth=npth if npth.exists() else O/f'reproducibility/controlled_inputs/{c}/frozen_nodes.csv';n=pd.read_csv(npth);")
   s=s.replace("e=pd.read_csv(ep);", "ep=ep if ep.exists() else O/f'reproducibility/controlled_inputs/{c}/frozen_edges.csv';e=pd.read_csv(ep);")
   s=s.replace("n=pd.read_csv(R/inv.set_index('cohort').loc[c,'source']).set_index('node_id');", "npth=R/inv.set_index('cohort').loc[c,'source'];npth=npth if npth.exists() else O/f'reproducibility/controlled_inputs/{c}/frozen_nodes.csv';n=pd.read_csv(npth).set_index('node_id');")
  p.write_text(s,encoding='utf-8')
 # common.py reads its legacy protocol but no source data until functions are invoked.
 p=d/'followup_code/common.py';s=p.read_text(encoding='utf-8');s=s.replace("sys.path.insert(0,str(R/'validation/external_biology'))","sys.path.insert(0,str(O.parent/'external_biology'))\nsys.path.insert(0,str(R/'validation/external_biology'))");p.write_text(s,encoding='utf-8')

def master():
 rows=[]
 specs=[('final_statistics/audit/01_trajectory_inventory.csv','accepted_frozen_forest','SCORE02'),('final_statistics/audit/technical_covariate_sensitivity.csv','accepted_frozen_forest','SCORE04'),('final_statistics/audit/08_three_trajectory_summary.csv','historical_including_uncorrected_alias','SCORE05'),('final_statistics/audit/GSE194123_alias_corrected_summary.csv','corrected_alias_not_new_experiment','SCORE05'),('final_statistics/audit/07_gse242330_programme_scores.csv','two_profiles_same_publication_as_GSE219011','SCORE07'),('final_statistics/audit/R2_supplemental_frozen_quartile_summary.csv','true_frozen_pseudotime_endpoint_not_clinical_labels','SCORE05'),('reproducibility/project_dependencies/base/malignant_followup/dataset_programme_summary.csv','original_clinical_group_effects_not_tau','SCORE05'),('final_statistics/followup/NEW_EXTERNAL_REFERENCE_RESULTS.csv','unordered_author_label_reference','SCORE08'),('figure_source_data/MainB_C_branch_counts.csv','internal_structural_not_validated_lineage','SCORE09'),('figure_source_data/R2_INTERMEDIATE_PROGRAMME_EFFECTS.csv','internal_competitive_enrichment','SCORE11'),('final_statistics/controlled_panel_associations.csv','new_conditional_same_roster_refit_not_accepted_forest','SCORE04'),('final_statistics/controlled_paired_panel_differences.csv','new_conditional_paired_block_comparison','SCORE04'),('final_statistics/controlled_external_directions.csv','new_conditional_external_direction_matching','SCORE05'),('final_statistics/controlled_coverage.csv','offered_and_common_state_denominators','SCORE12')]
 for rel,scope,definition in specs:
  d=pd.read_csv(O/rel)
  for i,r in d.iterrows():
   context={k:r[k] for k in d.columns if k in ['cohort','reference_id','reference','analysis','programme','replicate','stage','method','condition','scale_um','competitor']}
   for k in d.select_dtypes(include='number').columns:
    rows.append(dict(record_id=f'R{len(rows)+1:06d}',scope=scope,definition_id=definition,source_table=rel,source_csv_line=int(i+2),source_column=k,selector=json.dumps(context,ensure_ascii=False),metric=k,value=r[k],status='NA' if pd.isna(r[k]) else 'OBSERVED',independent_unit='see definition and source table; states/genes are not patient repeats'))
 pd.DataFrame(rows).to_csv(O/'BIOLOGICAL_RESULTS_MASTER_TABLE.csv',index=False)
 # Record exact schema and every complete table, not only the compact master extracts.
 index=[]
 for p in sorted((O/'final_statistics').rglob('*.csv')):
  index.append(dict(path=p.relative_to(O).as_posix(),sha256=sha(p),bytes=p.stat().st_size,role='complete table incl. unfavourable and NA results; compact master indexes selected main metrics'))
 pd.DataFrame(index).to_csv(O/'reproducibility/FINAL_STATISTICAL_TABLE_INDEX.csv',index=False)

def manuscripts():
 ass=pd.read_csv(O/'final_statistics/controlled_panel_associations.csv');delta=pd.read_csv(O/'final_statistics/controlled_paired_panel_differences.csv');five=ass[ass.scale_um.eq(500)]
 held=five[five.condition.eq('held14')][['cohort','method','n_states','rho','partial_rho','partial_low','partial_high']]
 write('CONTROLLED_METHOD_COMPARISON_REPORT.md','''# Controlled conditional ordering comparison

All three FULL offered fitting rosters were used: R0 2,599, R1 439, R2 8,298. Six cohort-by-feature jobs generated all four ordering labels. This is design A: existing memberships, source states and region/identity cohorts were supplied; design B whole-forest discovery was NOT_RUN. No claim of full multi-root recovery follows.

Four labels represent THREE distinct orders: CellRank-on-DPT and PAGA+DPT use exactly the same DPT. CellRank transition kernels were computed on R2, but its native GPCCA terminal layer timed out at 180 s in BOTH feature conditions. Its DPT ordering remains available; this is not a successful complete R2 CellRank fate analysis. Failures remain in native status.csv files. Palantir required enabling its standard JIT backend on R2; no mathematical parameter changed (NATIVE_EXECUTION_AMENDMENT.md). The first interrupted attempt and resumed execution are retained. Wall time/RSS are audit records, not an unqualified speed benchmark.

All methods receive identical state/member identities, original WholeCell count features, shared raw-cell Pearson-residual/member-mean PCA15 and fixed biological source per condition. MORPH additionally uses spatial candidates/count agreement, and R2 clinical stage admissibility; these information modalities differ. Nuclear evaluation expression is unchanged for every method. The exclusion condition removes all fourteen panel genes BEFORE depth/residual/PCA/graph fitting, in addition to original identity priors. It does not reselect roots or state memberships. Root and membership conditioning therefore remain an independence limitation. The other 43 programme scores overlap fitting features and are internal diagnostics, not held-out programmes.

## Actual held14 results, 500 μm physical blocks

'''+table(held)+'''

## Paired partial-rank differences at all prespecified scales

'''+table(delta[delta.condition.eq('held14')][['cohort','competitor','scale_um','delta_partial','partial_low','partial_high']])+'''

Intervals use 500 identical physical-block draws per paired method comparison. They describe uncertainty within this one section, not population or donor generalization. 250/500/750 μm scales are all retained. The primary 500 μm display was specified in the protocol, not selected by rankings. No new seeds or parameters were added after seeing results. Across 25,704 planned gene/programme/condition/method/scale rows, 999 block-sign-flips and one joint BH correction were used; low-block and failed tests contribute p=1 to the family. Endpoint/shape bootstrap intervals and LODO classes are descriptive and not interchangeable with that hypothesis test.

R1 is worse than both distinct baselines after exclusion; this is retained. R0 has no clear held-out partial advantage. R2 has a positive adjusted difference against DPT but weaker absolute association, no clear primary-scale adjusted advantage over Palantir, and different spatial/clinical modalities. Therefore no consistent overall biological ordering superiority is established. Stronger internal correlation is not time/lineage accuracy. The old 1,201-state evaluation used unequal fits and remains exploratory; the present full-roster conditional comparison supersedes it only for this scoped ordering question, not the accepted visual forest.
''')
 stage=pd.read_csv(O/'final_statistics/audit/07_gse242330_programme_scores.csv');frozen=pd.read_csv(O/'final_statistics/audit/technical_covariate_sensitivity.csv');enrich=pd.read_csv(O/'figure_source_data/R2_INTERMEDIATE_PROGRAMME_EFFECTS.csv')
 methods=r'''## Biological reference matching and controlled within-cohort comparison

We preserved the accepted MORPH state forest, root orientation and original biological programme definitions. Analyses involved 2,599 stromal states (18,489 constituent cells), 439 B-cell states (1,637 cells) and 8,298 malignant epithelial states (51,471 cells) from one Xenium breast section. A state is an observed-member, coordinate-aggregated metacell, not an independent patient. The complete original assay comprised 313 genes and 167,780 cells; 99,224 core cells contributed to 16,985 states across all cohorts. S0–S3 denote rank quartiles of source-conditioned pseudotime, not observed time or differentiation labels.

For each expression view separately, cell depth was the total of the 313 assayed genes. Counts were scaled to the median strictly positive depth over all original cells and transformed by natural log(1+x), before taking the equal-weight mean over the exact members of each state. This is median-depth normalization, not transcriptome CPM. Nuclear counts arose from the retained Q20 molecule assignment. For a fixed marker panel we averaged per-gene z scores across the states in the evaluated cohort. The panels were PCOLCE/FBLN1/MMP2/MMP1, MZB1/PRDM1/TNFRSF17/DERL3/SLAMF7/TENT5C and FASN/SCD/SQLE/SEC24A. SEC24A was interpreted as COPII cargo transport, not a lipid-synthesis enzyme. The unchanged original 43 programmes retained their separate original global-state normalization.

An endpoint effect was the S3-minus-S0 mean divided by the population SD (ddof=0) of the four quartile means. We separately retained the original DCIS-versus-invasive group effects, which do not use pseudotime. Direction concordance was matching nonzero finite effect signs over a prespecified evaluable gene set; across-gene Spearman correlation used genes as its units. Source-specific exclusions and broad-intersection rules are supplied rather than pooled. GSE194123 FAM46C was mapped to TENT5C by exact alias resolution; the uncorrected five-gene result was retained. Paired-source bootstrap intervals with only two donors or three experiments were treated as descriptive resampling intervals, not population confidence intervals. The mean of exhaustive symmetric sign reversal, 50%, is an algebraic expectation and was not regarded as an empirical discriminatory negative control.

For GSE242330, author-sorted MBC, prePB, PB and PC groups were aggregated separately within each of two library profiles. Pooled RSEC reads for each marker were divided by the total pooled reads over all assay genes, multiplied by one million, transformed with log(1+CPM), and averaged with equal weights over six markers. We evaluated all six stage pairs, Spearman and Kendall correlation, exact two-sided permutations of four ordered states, twelve response-only leave-one-marker-out profiles and all fixed matched-background attempts. The matched background was exploratory and was not an independently preregistered confirmatory test. GSE242330 and GSE219011 are linked to the same integrative plasma-cell publication (PMID 38643512); accession separation does not establish independent study replication or donor disjointness. GSE194123 is linked to PMID 35202088.

We fitted all four method labels to the full identical offered state rosters and feature sets under the frozen conditional design. Identity-prior genes were excluded in both conditions; a second condition excluded all fourteen fixed markers before preprocessing, PCA, and graph fitting. Fixed memberships and roots were not reselected. Shared expression preprocessing was raw-cell Pearson residuals (theta=100), PCA15 and member averaging. Native method graphs and kernels were retained: DPT used 30-neighbour Gaussian connectivity, 15 diffusion components and 10 DPT components; Palantir used its native diffusion kernel, 10 diffusion components and up to 500 waypoints. CellRank used 0.8 soft pseudotime kernel plus 0.2 connectivity kernel; PAGA retained native Leiden/PAGA. Both named DPT baselines share one identical DPT order. MORPH also uses spatial/count agreement and, for R2, stage-admissible edges; thus fitting rosters, expression, features and roots are matched while information modalities are not identical. This conditional evaluation does not test de novo root discovery or full lineage recovery.

Common finite source-connected states were used for each condition. Nuclear evaluation expression, programme definitions, quartile rules and five ranked covariates were identical across methods. Partial Spearman was the Pearson correlation of residual ranks after regression on an intercept, non-target nuclear depth, mean log1p nucleus area, log1p state mass and spatial x and y. Uncertainty used identical 500 physical-block bootstrap draws at 250, 500 and 750 micrometres, with refitted rank regressions for paired panel differences. Within-section residual cross-product block-sign flips (999) supplied association p values; a joint BH family contained all 25,704 planned rows. Failure and insufficient-block hypotheses contributed p=1. These procedures address spatial dependence within this section, not independent patient replication.

For the GSE176078 atlas we used author annotations, retained all cancer epithelial states and receptor groups, and evaluated CAF functional-state recognition by patient-held-out scoring. These cross-sectional annotations are not time or lineage truth and are partly expression-derived. The four-gene score does not depend on MORPH order. Frozen-topology structural subtrees were defined before expression comparisons, with at least 50 states, ten leaves, ten endpoint states and eight path edges; selected subtrees are disjoint and shared trunk states were not independent branch observations. Branch-versus-other-eligible-branch programme effects were paired by spatial block. The full three-scale, two-sign, 96-branch, 43-programme family contained 24,768 hypotheses. Intermediate competitive enrichment used measured set genes against the remaining assayed background, four prespecified adjacent/interior contrasts, three scales and two signs; 40,176 tests received joint BH adjustment. Detailed formulas, complete gene lists and raw-count examples accompany the statistical tables.
'''
 results='''## Biological programmes in the accepted forest

Frozen-order programme Spearman correlations were 0.434330 (R0), 0.452535 (R1) and 0.375923 (R2); corresponding five-covariate partial correlations were 0.442175, 0.469837 and 0.345228. These are internal associations, not held-out refits or lineage accuracy.

For B cells, GSE219011 showed matching endpoint directions for 6/6 fixed genes (across-gene rho=0.314286; two endpoint-paired donors), while alias-corrected GSE194123 showed 6/6 (rho=0.485714; three paired experiments). The original alias-incomplete result, 5/5 and rho=0.8, remains in the archive and is not a separate replication. Broad measured-intersection agreement was 152/227 and, after alias repair, 166/261; the earlier GSE194123 value was 165/260. Separate four-method common-denominator analyses use different explicitly retained universes.

The six-marker GSE242330 score increased MBC→prePB→PB→PC in both profiles. The eight observed scores were:

'''+table(stage[['replicate','stage','n_cells','programme_score']])+'''

PC−MBC differences were 3.680509 and 3.065978. Each profile had Spearman rho=1 and Kendall tau=1 and matched all six stage-pair directions, but the exact two-sided four-stage permutation p value was 0.083333. All 12 response-only leave-one-marker-out profiles remained strictly increasing. Only 58 of 10,000 attempted background sets satisfied the fixed matching constraints; the plus-one exploratory fraction was 1/59. These observations support secretory-state interpretation without establishing significant true-time recovery. GSE219011 and GSE242330 share a source publication; donor independence was not established.

Stromal external agreement remained modest: WI-38 TGF-beta-minus-control contrasts at days 1 and 20 each matched 2/4 directions. The tissue-matched atlas contained 6,573 CAFs; 18 of 26 patients met the main evaluation criteria. The fixed ECM panel gave macro-AUROC 0.560311 (patient bootstrap interval 0.508234–0.609994) and macro-AUPRC 0.572319 for unordered author CAF labels; mean positive prevalence was 0.518181. Patient-mean myCAF-versus-MSC/iCAF effects matched 2/4 frozen endpoint directions with across-gene rho=-0.4. Tissue matching did not establish stronger temporal agreement, and the atlas score is not a measure of MORPH ordering accuracy.

For malignant epithelium, the original clinical-group comparisons against GSE66301, GSE41227, GSE59246 and GSE3893 matched respectively 2/4, 1/4, 2/4 and 1/4 directions. The distinct frozen-pseudotime S3−S0 comparisons matched 1/4, 0/4, 1/4 and 0/4. All subtype analyses were retained. The specimen was ER+/HER2+/PR−, but PAM50 was not verified; the favourable Luminal B subgroup was therefore not selected as the primary reference. GSE176078 supplied 24,489 author-labelled cancer epithelial cells from 20 patients for unordered expression comparison, without ordered metabolic ground truth. GSE195861 remained NOT_RUN because original barcode-level malignant annotations were not obtainable; a later metadata table lacked cell identifiers sufficient for linkage.

Topology-derived structural subtrees comprised 24 R0 branches (1,450 states; 1,149 trunk/residual states) and 72 R2 branches (4,508 states; 3,790 trunk/residual). At 500 micrometres, 21 and 56 branches were testable, and 9/21 and 18/56 had at least one corrected programme difference. These are internal functional associations of structural branches, not validated biological lineages. MMP1, MMP2 and SQLE displayed internal intermediate peaks, but spatial-block peak intervals crossed zero; SCD was nonmonotonic and still maximal in S3. At the programme level, measured Adipogenesis (seven genes) and p53 (six genes) contrasts showed competitive intermediate enrichment, with effects 0.048196 and 0.079686 and global q=0.032178 and 0.016081, respectively. This evidence does not establish activation of complete unmeasured pathways.

## Controlled comparison is mixed rather than uniformly favourable

All six same-roster refits produced the four named ordering outputs, with three distinct orders. Held14 common coverage was 2,590/2,599, 428/439 and 8,258/8,298. At 500 micrometres the results were:

'''+table(held)+'''

R1 MORPH partial rho was below DPT and Palantir, with paired differences -0.200033 (interval -0.262527 to -0.136437) and -0.160607 (-0.232325 to -0.089321). R0 showed no clear excluded-marker partial advantage. R2 showed a positive adjusted difference relative to DPT, 0.105966 (0.040903–0.160732), but its absolute partial rho was 0.145782 and its difference from Palantir, 0.050711 (-0.003865–0.109834), was inconclusive at the primary scale. All three block scales and negative results are retained. R2 CellRank GPCCA terminal inference timed out in both conditions; its shared DPT order and kernel were available, but terminal-layer success is not claimed. These findings do not support uniform superiority in functional ordering or lineage reconstruction.
'''
 discussion='''## Interpretation and limits

The biological results support a bounded interpretation: MORPH provides a spatially organized, source-conditioned representation with interpretable B-cell secretory progression and internally heterogeneous stromal and epithelial programmes. The strongest external directional evidence concerns the fixed B-cell panel, not a universally validated lineage. Perfect agreement across six markers is a gene-level descriptive count with only two or three paired reference sources. Two accessions share a publication, donor overlap remains unresolved, and four-stage exact permutations are not conventionally significant. These constraints preclude claims of near-perfect biological accuracy or externally established pseudotime.

The new controlled refits remove the unequal-fitting-roster confound of the earlier exploratory comparison, but do not establish a stable overall advantage. The favourable adjusted R2 comparison against DPT is accompanied by weak absolute association, an inconclusive primary comparison against Palantir, method-specific spatial/clinical inputs and poorer R1 results. It should be reported as a conditional section-specific observation, together with the negative cohorts, rather than a general performance claim. The two DPT labels are not independent estimates. No complete de novo root or lineage benchmark was performed here.

Clinical pathology and continuous metabolic order are different targets. Replacing the original DCIS/invasive contrast with a pseudotime endpoint changes the estimand and in this case does not rescue pathology concordance. Clinical receptor status does not identify PAM50 Luminal B. The unordered breast atlas adds cell-state context, but cannot validate a DCIS-to-IDC lineage. CAF classification scores are independent of the MORPH ordering and involve author expression-defined labels; they cannot measure superiority of its tree.

Structural branches are reproducible partitions of the retained topology, with internal programme differences in subsets of testable branches. They are not yet independently validated lineages; threshold sensitivity and absence of matched topology-perturbation ensembles remain limitations. Single-gene intermediate peaks were not spatially robust, while two measured programme sets provided internally corrected intermediate contrast evidence. Targeted-panel coverage limits pathway interpretation. More complexity, branches or nonmonotonic curves would not itself indicate higher accuracy.

The results can be frozen for these explicit descriptive, internal-statistical and exploratory claims. They do not establish biological lineage truth, general superiority, comprehensive malignant-state accuracy or complete independent pathway activation. Frozen implementation, complete failures, source hashes and numerical replay inputs are supplied, and unfavourable reference results are retained.
'''
 suppmethods='''## Supplementary computational specification

The 18-field score ledger provides fourteen metric families covering counts-to-state expression, rank quartiles, endpoints, programme/partial associations, external effects, pseudobulk scores, atlas recognition, topology, shape classification and competitive contrasts. CSV source line/column selectors in the master table resolve each selected numerical result. Exact per-state method orders, five covariates, evaluation responses, gene rosters, graph matrices, parents, Palantir probabilities and CellRank transition/status files are retained.

Quartile shape classification uses a tolerance of 0.1 times the four-mean range; flat curves have range at most 1e-12. A single positive adjacent change labels early/intermediate/late activation; multiple nonnegative changes label monotonic increase; analogous negative changes label monotonic decrease. Interior maxima or minima outside the tolerance label intermediate activation or transient repression; remaining shapes are other nonmonotonic. All 313 genes and all 43 original programmes are evaluated, not just favourable examples. Stability tables include full physical-block resampling and leave-one-block-out results at all three scales. The classification is descriptive and may vary with binning.

Original topology partition rules, thresholds, full branch memberships and negative branch tests are retained. Shared trunk/residual states are explicit. The 24,768-hypothesis branch family and 40,176-hypothesis new enrichment family are separate from historical enrichment and from the 25,704-hypothesis controlled family. A branch being functional means at least one programme meets the corrected threshold among testable branches, not that every branch or gene has been externally confirmed.

The pre-run protocol, import-source hashes, seeds and technical amendments are retained. PCA seed was 42, native graph seed 202610440, paired panel bootstrap seed 2026112601 and residual block-sign seed 2026112602. Native layers retained their specified timeouts and failures. The locked design is a local analysis freeze rather than prospective public preregistration. The separate historical six-target R1 refit results (partial rho 0.443714 WholeCell, 0.566514 Nuclear) use other fitting/evaluation views and denominators and are never relabelled as the new all-fourteen excluded refits.

All data-source and marker papers were checked against downloaded GEO/HGNC/PubMed/Crossref records. Citation metadata establish source identity, not stronger biological causality than the original experiment. The 14-marker audit records context limitations. In particular, SEC24A supports cargo transport context, SLAMF7 and TNFRSF17 are state/identity-related, and a correlated state programme is not direct proof of mechanistic driving. Downloaded public metadata and their hashes are supplied; large original matrices are referenced rather than duplicated.
'''
 suppresults='''## Supplementary completeness and retained null findings

The master table and complete indexed CSVs retain the original alias-incomplete GSE194123 result and its exact correction; old broad intersections and later shared denominators are distinct. All GSE110021 stimulation groups, all four pathology references and all GSE59246 subtypes remain available. No negative dataset was excluded to improve agreement. Theoretical symmetric sign reversal is explicitly not an empirical negative control.

The eight author-stage pseudobulk scores, all 48 marker-by-stage count rows, twelve leave-one-marker-out profiles, all six pairwise stages per profile and all 10,000 matched-background attempts are supplied. The 58 accepted sets and plus-one fraction are exploratory; the two library profiles are not established independent donors. GSE219011 and GSE242330 share the integrative plasma-cell publication.

All 313 assay genes have readable four-quartile heatmaps (ten pages per cohort), and all 43 programme statistics and dynamic classes are retained. Three block scales, complete gene effects, paired differences and state coverage are supplied for all six new fits. DPT outputs are identical across two baseline labels, and the CellRank R2 GPCCA failures are explicit. The present controlled result does not establish a consistent MORPH advantage.

The GSE176078 CAF score has only modest recognition (macro-AUROC 0.560311), direction concordance 2/4 and rho=-0.4. Cancer epithelial expression patterns are unordered; several patient-mean pair correlations have intervals crossing zero. GSE195861 has counts but lacks linkable original malignant annotations. The specimen lacks verified PAM50. Matched R0/R2 topology perturbation refits and independent intermediate-state ground truth were unavailable. Consequently no malignant-state AUROC, biological-lineage branch accuracy or general causal claim is supplied.
'''
 legends='''## Main Figure A. Biological interpretation and external directional references

(A) The three accepted frozen spatial state forests; colour intensity denotes within-cohort inferred rank. Roots, edges and state memberships are unchanged. (B) Fixed fourteen-gene expression in S0–S3; each row is standardized over its four means. These are pseudotime quartiles without observed time labels. (C) Nuclear programme Spearman and five-covariate partial correlations; n=2,599, 439 and 8,298 states from one section. (D) All principal reference direction counts, including the unordered CAF reference and all four pathology datasets. Clinical-group and genuine frozen-pseudotime endpoints are distinguished; neither is lineage accuracy. (E) Six B-cell marker effects in the frozen forest and two external endpoint references; n=6 genes, two paired donors for GSE219011 and three paired experiments for GSE194123. FAM46C is mapped to TENT5C. (F) Two author-stage pseudobulk library profiles, with four FACS-defined stages each, not four patients. Exact two-sided permutation p=0.083333 per profile. GSE242330 and GSE219011 share a publication; donor disjointness is unverified.

## Main Figure B. Internal structural and intermediate functional heterogeneity

(A) Disjoint topology-defined subtrees and grey shared trunk/residual states, not validated biological lineages. (B) All 96 branches for six fixed display programmes; the complete original 43-programme statistics are supplied. (C) Extracted, testable and functionally different branch counts; primary denominators are 21/24 and 56/72, with 9/21 and 18/56 having at least one corrected programme difference. Correction spans 24,768 planned tests. (D) Complete 20-bin frozen-order curves for MMP1, MMP2, SQLE and SCD, standardized within each displayed curve. (E) Intermediate-maximum-minus-endpoint-maximum effects and 500 micrometre physical-block bootstrap intervals; all shown intervals cross zero. (F) Intermediate pooled S1/S2 versus pooled S0/S3 competitive block effects for measured Adipogenesis (seven genes) and p53 (six genes), with 97 paired blocks. Displayed intervals are block-mean Student intervals and displayed global q values derive from the full 40,176-test family. This is internal measured-gene evidence, not complete pathway activation or independent time validation. Panel F is a labelled post-analysis selection of the two previously identified original-programme effects, not a new confirmatory family.

## Main Figure C. Controlled same-roster target-excluded conditional comparison

Left: whole offered cohorts were refitted after all fourteen marker genes were removed before preprocessing and graphs; common finite states are R0 2,590, R1 428 and R2 8,258. Points are fixed-panel partial Spearman correlations; intervals use 500 common physical-block bootstrap draws at the prespecified primary scale of 500 micrometres. Right: paired MORPH-minus-comparator partial correlations with the same draws. All cohorts and all four labels are shown, including unfavourable R1 results. CellRank-on-DPT and PAGA+DPT share exactly one DPT order and are not independent evidence. R2 CellRank terminal GPCCA inference timed out; its DPT order remains available. MORPH uses spatial/count information and R2 stage admissibility; baseline expression inputs do not include these modalities. Thus equal states/features/roots do not imply identical information, and these are within-section conditional associations, not de novo root or lineage accuracy. All scales and unadjusted associations appear in supplementary tables.

## Supplementary figures and source data

All313Genes_R0/R1/R2.pdf contain ten pages per cohort, with every assay gene named and row-standardized over four frozen quartile means. Controlled_same_input_panel_associations shows both feature conditions for all cohorts; Controlled_held14_paired_differences shows all primary paired differences, including null and negative effects. The separate all-scale plot includes all 250/500/750 micrometre contrasts. The alias panel explicitly contrasts the historical five-gene and corrected six-gene results; these are the same reference experiment. Retained historical figures are provenance candidates, not newly validated experiments; use SUPPLEMENTARY_RETAINED_FIGURE_INDEX.csv to avoid citing an old alias-incomplete graphic as the current result. Every newly assembled panel has CSV source data.
'''
 texts={'FINAL_MANUSCRIPT_METHODS':methods,'FINAL_MANUSCRIPT_RESULTS':results,'FINAL_MANUSCRIPT_DISCUSSION':discussion,'FINAL_SUPPLEMENTARY_METHODS':suppmethods,'FINAL_SUPPLEMENTARY_RESULTS':suppresults,'FINAL_FIGURE_LEGENDS':legends}
 for name,text in texts.items():
  write(name+'.md',text)
  # Plain prose tables become native tabular environments. No markdown syntax leaks into TeX.
  def esc(x):
   for a,b in [('\\','\\textbackslash{}'),('&','\\&'),('%','\\%'),('_','\\_'),('#','\\#'),('μ','\\ensuremath{\\mu}'),('ρ','\\ensuremath{\\rho}'),('→','\\ensuremath{\\rightarrow}'),('−','-'),('–','--'),('β','\\ensuremath{\\beta}')]:x=x.replace(a,b)
   return x
  tex=[];intable=False
  for line in text.strip().splitlines():
   if line.startswith('|'):
    vals=[v.strip() for v in line.strip('|').split('|')]
    if all(v=='---' for v in vals):continue
    if not intable:tex.append('\\begin{center}\\scriptsize\\begin{tabular}{'+'l'*len(vals)+'}');intable=True
    tex.append(' & '.join(esc(v) for v in vals)+r' \\');continue
   if intable:tex.append('\\end{tabular}\\end{center}');intable=False
   tex.append('\\subsection*{'+esc(line[3:])+'}' if line.startswith('## ') else esc(line))
  if intable:tex.append('\\end{tabular}\\end{center}')
  write(name+'.tex','% Standalone fragment; requires normal manuscript document wrapper.\n'+'\n'.join(tex))
 write('FINAL_BIOLOGICAL_VALIDATION_REPORT_CN.md','''# MORPH 生物学验证最终交付（2026-11-26）

## 结论与冻结边界

六组完整状态重拟合和全部25,704行功能评分已完成；四个方法名称对应三种真实排序。可冻结为“有明确边界的生物学解释与条件排序比较”，不能冻结为“全面优于基线的真实谱系准确率”。未修改既有论文、冻结算法、根、树边或历史结果；本轮不上传 GitHub。14基因排除是实际重新构图/拟合，不是删除评价表行。

## 新比较的真实结果

'''+table(held)+'''

500 μm 空间区块为预定主显示尺度，250/750 μm 全部保留。R1 排除基因后 MORPH 明显低于 DPT 和 Palantir；R0 无明确调整后优势。R2 相对 DPT 的调整后差异为0.105966，区间[0.040903,0.160732]；相对 Palantir 为0.050711，区间跨零。其绝对调整后ρ仅0.145782，且 MORPH 额外使用空间/临床阶段信息。不能选择性只写 R2。CellRank 两个 R2 条件的 GPCCA 终点层180秒超时，排序与转移核可用，不能称完整终点推断成功。两个 DPT 方法完全共享排序。设计A完成，完整发现设计B未开展。

## 固定森林的生物学结果

R0/R1/R2分别2599/439/8298状态；原固定程序ρ与调整后ρ见下表，和新拟合分开保存。

'''+table(frozen)+'''

R1外部固定面板两套端点参考均6/6，跨基因ρ分别0.314286/0.485714，配对来源仅2/3。GSE194123旧5/5、ρ0.8是别名未修正结果，保留但不当独立实验。GSE242330八个分数从实际48行counts/全测量基因深度复算，两个profile严格上升；4阶段精确双侧p=0.083333，不是显著时间准确率。12/12去一基因稳定性属于response敏感性，不是重新拟合。背景匹配仅58/10000通过，探索性1/59。重要：GSE219011和GSE242330同属PMID38643512，不能称三项独立研究。

R0组织匹配后仍2/4、ρ=-0.4，CAF识别AUROC0.560311[0.508234,0.609994]，没有证据说明组织匹配挽救方向一致性。该分类分数不使用MORPH排序。R2四套临床对比2/4、1/4、2/4、1/4；真正tau端点1/4、0/4、1/4、0/4，均保留。ER+/HER2+/PR−已核验，PAM50未核验，不能挑LumB。20患者24489癌上皮仅无序功能表达参考。GSE195861缺可连接原作者恶性barcode标签，NOT_RUN。

R0/R2提取24/72个结构分支，21/56可检验，9/21及18/56存在校正后功能差异；是内部结构解释，不是真实谱系。MMP1/MMP2/SQLE峰值区间跨零。R2测量Adipogenesis与p53的中间竞争性效应见下表，不能外推完整通路激活。

'''+table(enrich[['term','n_measured_genes','n_paired_blocks','competitive_effect','q_global']])+'''

## 证据与投稿安排

主图候选A给固定轨迹、完整参考计数及B-cell阶段；B给分支/中间功能及不确定性；C给三轨迹全部受控比较及不利结果。主文建议A+C，B可作补充或第三候选，避免主文强调未外部确认分支。主图提供PDF/SVG/PNG和300dpi RGB TIFF；8pt主体、9pt标题，尺寸7.5英寸、符合当前PLOS宽度/高度上限。最终排入论文时仍须按整篇稿件统一图号和引用。补充保留全部313基因、43程序、全尺度差异、别名审计、全部阴性/NA结果。历史figure仅作来源，不自动视为最终选图。

每项核心分数都有18字段证据链、真实原始计数例子与代码函数；master表逐项给源CSV行列，完整表另列索引。独立外部方向参照、内部统计、探索比较及不支持结论在claim矩阵分开。冻结果不代表所有潜在问题已解决：单组织切片、无独立R0/R2真实时间或谱系、作者表达标签非完全独立、PAM50和恶性barcode缺失、无完整拓扑扰动ensemble、信息模态不同、R2终点层超时。不得写99%生物学准确率、真实DCIS-to-IDC谱系重建或全面优势。

## 文件与复现

详见README.md、RUN_COMMANDS.md、FINAL_REPRODUCIBILITY_REPORT.md及FINAL_FILE_HASHES.sha256。论文六类英文片段同时提供TeX和Markdown，未修改原manuscript。压缩包是当前目录/MORPH_Final_Biological_Validation.zip。大型原始GEO/Xenium矩阵不重复打包，来源/哈希和必要统计输入随包；六组拟合必要的原始成员计数已精简打包。历史版本名只在不可改写的算法依赖和来源记录中保留，公开论文名称为MORPH。
''')

def claims():
 items=[('A','R1 fixed-panel external endpoint direction consistency','6/6 and6/6;rho .314286/.485714','MainA D-E','external molecular direction;two/three paired sources;not lineage truth','final_statistics/audit/GSE194123_alias_corrected_summary.csv'),('A','R1 author-stage secretory progression','two4-stage profiles;exact p=.083333','MainA F','same publication asGSE219011;donor independence unverified','final_statistics/audit/07_gse242330_programme_scores.csv'),('B','Frozen R0/R1/R2 programme associations','internal unadjusted and five-covariate partial','MainA C','not target-excluded refits','final_statistics/audit/technical_covariate_sensitivity.csv'),('A','Breast CAF tissue matching is limited','2/4;rho−.4;AUROC .560311','Supp atlas','unordered expression-derived author labels;score not MORPH-dependent','final_statistics/followup/NEW_EXTERNAL_REFERENCE_RESULTS.csv'),('A','R2 pathology agreement remains weak','clinical2/4,1/4,2/4,1/4;true tau1/4,0/4,1/4,0/4','MainA D','two estimands;all subtypes retained','final_statistics/audit/R2_supplemental_frozen_quartile_summary.csv'),('B','Structural branches have internal functional heterogeneity','9/21 and18/56 testable branches','MainB A-C','not independent biological lineages;threshold sensitivity','figure_source_data/MainB_C_branch_counts.csv'),('B','Measured R2 programme intermediate contrast','7geneAdipoq .032178;6genep53q .016081','MainB F','internal limited panel;not entire pathway activation','figure_source_data/R2_INTERMEDIATE_PROGRAMME_EFFECTS.csv'),('C','Individual intermediate peaks need further validation','MMP1/MMP2/SQLE intervals cross0','MainB D-E','descriptive peak;no independent time reference','figure_source_data/MainB_E_intermediate_intervals.csv'),('C','R2 conditional held14 association better than DPT after adjustment','partialdelta .105966 primaryCI .040903–.160732','MainC','single section;extra spatial/stage modalities;not accuracy','final_statistics/controlled_paired_panel_differences.csv'),('C','R1 conditional held14 comparison is unfavourable','MORPH .371097<DPT .571129<Palantir .531704 is NOT a rank chain; actual ordering DPT>Palantir>MORPH','MainC','retain negative comparisons;three unique orders','final_statistics/controlled_panel_associations.csv'),('C','R0 conditional held14 partial advantage unsupported','pairedCIs cross0','MainC','not proof of equivalence','final_statistics/controlled_paired_panel_differences.csv'),('D','Universal MORPH biological superiority','NOT_SUPPORTED','none','R1 negative,R0null,R2scoped','CONTROLLED_METHOD_COMPARISON_REPORT.md'),('D','True developmental or DCIS-to-IDC lineage accuracy','NOT_SUPPORTED','none','no independent lineage ground truth','BIOLOGICAL_SCORE_DEFINITION_AND_PROVENANCE.md'),('D','Luminal B match of original tissue','NOT_FOUND','none','ER/HER2 does not imply PAM50','final_statistics/followup/SOURCE_TUMOUR_SUBTYPE_EVIDENCE.csv'),('D','GSE195861 independently labelled malignant validation','NOT_RUN','none','missing linkable original malignant barcode','FINAL_BIOLOGICAL_VALIDATION_REPORT_CN.md'),('D','All four complete native methods succeeded onR2','NOT_SUPPORTED','none','GPCCA timeout for bothconditions','controlled_fits/R2-b0/held14/status.csv')]
 rows=[]
 for i,(grade,claim,num,fig,limit,source) in enumerate(items):rows.append(dict(claim_id=f'C{i+1:02d}',evidence_class=grade,claim=claim,actual_result=num,recommended_figure=fig,limitations=limit,source=source,manuscript_location='Results with limitation; see manuscript fragments' if grade!='D' else 'do not claim;state limitation',independence='external reference direction/labels,not guaranteed statistical independence' if grade=='A' else 'internal/conditional/exploratory;not independent lineage truth',status='UNSUPPORTED' if grade=='D' else 'BOUNDED_SUPPORTED'))
 rows[9]['actual_result']='MORPH .371097; DPT .571129; Palantir .531704; DPT>Palantir>MORPH'
 pd.DataFrame(rows).to_csv(O/'MANUSCRIPT_CLAIM_EVIDENCE_MATRIX.csv',index=False)

def readme():
 write('README.md','''# MORPH final biological validation

This directory is an immutable-result handoff assembled on 2026-11-26. Start with FINAL_BIOLOGICAL_VALIDATION_REPORT_CN.md, CONTROLLED_METHOD_COMPARISON_REPORT.md and BIOLOGICAL_SCORE_DEFINITION_AND_PROVENANCE.md. The accepted visual forest is unchanged; new controlled refits are experimental, conditional within the original cohorts, with extra MORPH spatial/stage information. All negative and failed results are included. Four labels share only three distinct orders; R2 CellRank terminal GPCCA failed while DPT order remained available.

- BIOLOGICAL_RESULTS_MASTER_TABLE.csv: selected final metrics with source table, CSV line and column. Complete tables: final_statistics/ and controlled_statistics/.
- MANUSCRIPT_CLAIM_EVIDENCE_MATRIX.csv: independent external reference support, internal statistics, exploratory comparison and unsupported claims.
- main_figures/: three optional multi-panel candidates, not automatic manuscript replacement. See FINAL_FIGURE_LEGENDS.md and figure_source_data/.
- supplementary_figures/: all313 genes, all-scale comparison and retained historical figures. Retained does not mean selected final artwork.
- scripts/: actual new fitting/scoring/plotting/assembly/verification. reproducibility/project_dependencies/: byte-preserved frozen algorithm Python sources and prior helpers. Historical component names are import provenance, not a scientific version renaming.
- reproducibility/controlled_inputs/: exact state/member identities, sparse counts and mean-member operator. Large original assay matrices and molecule files are omitted; original source paths/hashes are retained in historical manifests and source audits. Nuclear state evaluation and original43 programme inputs are included.
- FINAL_MANUSCRIPT_*/FINAL_SUPPLEMENTARY_*: separate English fragments, both TeX and MD. They do not edit any existing manuscript.

Run the isolated numerical replay before any costly refit. Existing COMPLETE flags prevent accidental repeated full runs. Full refit outputs are provided; reproducing them afresh requires copying this directory to a separate work folder and removing only the corresponding copied output job folder/COMPLETE flag. Never delete accepted project inputs or historical outputs. Package versions and a Windows reproduction command file are included; exact cross-platform floating-point order is not guaranteed. This package makes no claim of public preregistration, universal ordering superiority or lineage ground-truth accuracy.
''')
 write('RUN_COMMANDS.md','''# Reproduction commands (PowerShell)

From this finalization directory (or its extracted copy), use Python 3.13.9 matching reproducibility/PACKAGE_VERSIONS.json:

```powershell
python -m pip install -r reproducibility/requirements.txt
python scripts/portable_numerical_replay.py
python scripts/verify_final.py
```

The numerical replay does not access the original repository and does not refit any method. To recompute the existing full statistics from packaged orders, run in a separate copy: remove that copy's controlled_statistics/*/*/COMPLETE.json flags, then:

```powershell
python scripts/controlled_score.py
```

Full same-roster native refits are optional, costly, and unnecessary to inspect these results. In a separate copy only, move the target copied controlled_fits job directory elsewhere (the driver otherwise resumes/skips COMPLETE jobs), then run each desired condition and cohort:

```powershell
python scripts/controlled_fit.py --cohort R0-b0 --condition full_features
python scripts/controlled_fit.py --cohort R0-b0 --condition held14
python scripts/controlled_fit.py --cohort R1-b0 --condition full_features
python scripts/controlled_fit.py --cohort R1-b0 --condition held14
python scripts/controlled_fit.py --cohort R2-b0 --condition full_features
python scripts/controlled_fit.py --cohort R2-b0 --condition held14
python scripts/controlled_score.py
python scripts/final_figures.py
python scripts/final_comparison_figures.py
```

Do not run --prepare outside the original project: this one-time extraction requires original raw matrices and is already captured as packaged sparse counts/operators. Fitting and scoring fallback to packaged dependencies when original paths are absent. A JIT-only amendment for R2 is retained. CellRank GPCCA may time out; record native failure rather than asserting success from DPT availability. Cache directories are not science inputs and are excluded from the ZIP. Source/dataset reruns that genuinely require large original raw GEO/molecule files remain provenance-guided original-project tasks; this package contains exact stage-level raw count sufficient statistics and minimal numerical replay inputs, not a claim that every historical extraction can be rerun without downloading its original data.
''')

if __name__=='__main__':
 inputs();master();manuscripts();claims();readme();print('Final source, master, claim matrix and manuscript fragments assembled',flush=True)
