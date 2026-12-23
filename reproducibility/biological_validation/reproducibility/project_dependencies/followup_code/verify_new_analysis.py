"""New-task consistency checks only. Does not invoke previous 131-check suite."""
from common import *
from sklearn.metrics import roc_auc_score
def main():
 checks=[]
 def check(name,value,detail=''):
  checks.append(dict(check=name,passed=bool(value),detail=str(detail)))
  assert value,(name,detail)
 required=['REFERENCE_SELECTION_AUDIT.md','SOURCE_TUMOUR_SUBTYPE_AUDIT.md','STRUCTURAL_BRANCH_VALIDATION.csv','INTERMEDIATE_STATE_DYNAMICS.csv','NEW_EXTERNAL_REFERENCE_RESULTS.csv','FAIR_METHOD_COMPARISON.csv','BIOLOGICAL_FOLLOWUP_REPORT.md','MANUSCRIPT_READY_BIOLOGICAL_RESULTS.md']
 for f in required:check('deliverable '+f,(O/f).is_file())
 topo=read(O/'frozen_topology_checks.csv');assign=read(O/'structural_branch_state_assignments.csv');branch=read(O/'STRUCTURAL_BRANCH_VALIDATION.csv')
 for row in topo.itertuples():
  n=read(P[row.cohort]);e=read(P[row.cohort].with_name('FULL_STATE_EDGES.csv'));a=assign[assign.cohort.eq(row.cohort)];bb=branch[branch.cohort.eq(row.cohort)]
  check(row.cohort+' unchanged nodes',sha(P[row.cohort])==row.nodes_sha256);check(row.cohort+' unchanged edges',sha(P[row.cohort].with_name('FULL_STATE_EDGES.csv'))==row.edges_sha256)
  check(row.cohort+' complete disjoint partition',a.state_id.is_unique and set(a.state_id)==set(n.node_id))
  check(row.cohort+' size/leaves/path/endpoints',bool((bb.n_states>=50).all()&(bb.n_leaves>=10).all()&(bb.max_descendant_path_edges>=8).all()&(bb.n_S0>=10).all()&(bb.n_S3>=10).all()))
  check(row.cohort+' one root / legal tree',len(e)==len(n)-1 and e.target.is_unique and row.all_edges_earlier_to_later)
  check(row.cohort+' no duplicated subtree counts',int(bb.n_states.sum())==int((~a.is_shared_trunk).sum()))
 for f,n in [('NEW_INTERMEDIATE_COMPETITIVE_ENRICHMENT.csv',40176),('structural_branch_programme_tests.csv',24768)]:
  d=read(O/f);check(f+' family denominator',len(d)==n);check(f+' joint BH',np.allclose(bh(d.p),d.q_global,rtol=1e-10,atol=1e-14));check(f+' inadequate blocks not significant',not d.loc[d.n_paired_blocks<8,'significant'].any())
 d=read(O/'INTERMEDIATE_STATE_DYNAMICS.csv');meta,cat,scores,z=load()
 for c,g in [('R0-b0','MMP1'),('R0-b0','MMP2'),('R2-b0','SQLE'),('R2-b0','SCD')]:
  states=meta[(meta.cohort==c)&(meta.count_view=='Nuclear')];x=z['Nuclear'][0][states.state_id,z['Nuclear'][1].index(g)];q=states.quartile.str[1:].astype(int).to_numpy();means=np.array([x[q==i].mean() for i in range(4)]);r=d[d.cohort.eq(c)&d.view.eq('Nuclear')&d.feature.eq(g)].iloc[0]
  check(c+g+' raw frozen quartile means',np.allclose(means,[r[f'S{i}_mean'] for i in range(4)],atol=1e-12));check(c+g+' fixed peak estimand',np.isclose(max(means[1:3])-max(means[[0,3]]),r.intermediate_peak_effect))
 check('all 313 genes in each cohort/view',all(len(t)==313 for _,t in d[d.feature_type.eq('gene')].groupby(['cohort','view'])))
 check('all original43 nuclear programmes',all(len(t)==43 for _,t in d[d.feature_type.eq('original_programme')].groupby(['cohort','view'])))
 ext=read(O/'NEW_EXTERNAL_REFERENCE_RESULTS.csv');primary=ext[ext.programme.eq('fixed_ECM_four')&ext.analysis.eq('author_CAF_unordered_functional_state_recognition')].iloc[0];patients=read(O/'external_CAF_patient_metrics.csv');pc=patients[patients.programme.eq('fixed_ECM_four')&patients.status.eq('RUN')]
 check('primary patient macro AUROC denominator',len(pc)==18 and np.isclose(pc.AUROC.mean(),primary.macro_AUROC));check('primary patient cell denominator',int((pc.n_myCAF+pc.n_MSC_iCAF).sum())==int(primary.n_evaluation_cells))
 cells=read(O/'external_CAF_heldout_cell_scores.csv');vals=[]
 for patient,s in cells[cells.eligible_patient].groupby('patient'):vals.append(roc_auc_score(s.label,s.score))
 check('heldout cell scores reproduce macro AUROC',np.isclose(np.mean(vals),primary.macro_AUROC))
 fx=read(O/'external_CAF_four_gene_contrast.csv');check('CAF fixed panel 2/4 genuine negatives',len(fx)==4 and fx.direction_concordant.sum()==2 and set(fx[~fx.direction_concordant].gene)=={'FBLN1','MMP1'})
 hist=read(O/'execution_history/initial_exact_case_extraction/NEW_EXTERNAL_REFERENCE_RESULTS.csv');hp=hist[hist.programme.eq('fixed_ECM_four')&hist.analysis.eq('author_CAF_unordered_functional_state_recognition')].iloc[0]
 check('exact alias repair did not change primary AUROC',primary.macro_AUROC==hp.macro_AUROC and primary.AUROC_low==hp.AUROC_low and primary.AUROC_high==hp.AUROC_high)
 check('all43 programme definitions evaluable',len(patients.programme.unique())==44 and len(read(O/'external_programme_gene_coverage.csv'))==44)
 md=read(O/'external_statistical_inputs/atlas_evaluation_metadata.csv.gz',index_col=0);check('no Normal Epithelial treated as malignant',set(md.celltype_major)=={'CAFs','Cancer Epithelial'} and md.celltype_major.eq('Cancer Epithelial').sum()==24489)
 check('full library depths exact to authors',md.author_nCount_difference.eq(0).all())
 m=read(O/'FAIR_METHOD_COMPARISON.csv');check('same1201 eval states each method',m.n_states.eq(1201).all() and m.groupby('cohort').method.nunique().eq(4).all());cv=read(O/'method_coverage_scope.csv');check('baseline fit mismatch disclosed',not cv.same_fitting_states.any())
 blocked=ext[ext.reference.eq('GSE195861')];check('GSE195861 missing labels not fabricated',blocked.status.eq('NOT_RUN').all() and blocked.macro_AUROC.isna().all())
 # Save standalone proof without rerunning the previous audit suite or core algorithm.
 save(checks,'NEW_TASK_VERIFICATION.csv');(O/'QA.json').write_text(json.dumps(dict(n_checks=len(checks),all_passed=True,previous_131_check_suite_invoked=False,frozen_core_algorithm_run=False,scope='new follow-up numerical/source consistency checks only'),indent=2),encoding='utf-8');print(f'PASS {len(checks)} new-task checks; previous131 not invoked; frozen core not run',flush=True)
if __name__=='__main__':main()
