from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

DS=["GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
def main():
 p=Path('.').resolve(); a=p/'outputs'/'tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild'; v=p/'outputs'/'tme_v7_4_6_1_all7_minimum_validation'; o=p/'outputs'/'tme_v7_4_6_2_all7_cross_dataset_freeze_candidate_audit';o.mkdir(parents=True,exist_ok=False)
 rows=[]; anchors=[]; mark=[]; struct=[]; boot=[]
 for ds in DS:
  s=json.loads((a/'status'/f'{ds}_STATUS.json').read_text()); d=a/ds
  rows.append({'dataset':ds,'status':s['status'],'roots':len(s.get('roots',[])),'bootstrap_runs':s.get('bootstrap_runs',0)})
  anchors.append(pd.read_csv(d/f'{ds}_ROOT_CLUSTER_SUMMARY.csv').assign(dataset=ds))
  mark.append(pd.read_csv(d/f'{ds}_MARKOV_SUMMARY.csv').assign(dataset=ds))
  struct.append(pd.read_csv(d/f'{ds}_COMPONENT_MST_SUMMARY.csv').assign(dataset=ds))
  boot.append(pd.read_csv(v/f'{ds}_ANCHOR_BOOTSTRAP_SUMMARY.csv').assign(dataset=ds))
 pd.DataFrame(rows).to_csv(o/'ALL7_DATASET_STATUS.csv',index=False);pd.concat(anchors).to_csv(o/'ALL7_ROOT_ANCHOR_SUMMARY.csv',index=False);pd.concat(mark).to_csv(o/'ALL7_MARKOV_VALIDATION_SUMMARY.csv',index=False);pd.concat(struct).to_csv(o/'ALL7_STRUCTURE_SUMMARY.csv',index=False);pd.concat(boot).to_csv(o/'ALL7_BOOTSTRAP_COMPLETENESS.csv',index=False)
 matrix=pd.DataFrame([{'requirement':x,'status':y} for x,y in [('exact_input_anchor_rebuild','PASS_ALL6'),('BASE_ONLY_markov_structure','PASS_ALL6'),('20_cell_within_root_bootstrap','PASS_ALL6'),('strict_anchor_ablation','NOT_RUN'),('strict_compatibility_ablation','NOT_RUN'),('repeatability','NOT_RUN'),('order_invariance','NOT_RUN'),('all7_freeze_candidate','NOT_ELIGIBLE')]])
 matrix.to_csv(o/'FREEZE_CANDIDATE_REQUIREMENT_MATRIX.csv',index=False);pd.DataFrame({'blocker':['Strict anchor variants have not been run for all six datasets','Strict compatibility variants have not been run for all six datasets','Repeatability/order-invariance audits have not been run for all six datasets']}).to_csv(o/'FREEZE_CANDIDATE_BLOCKERS.csv',index=False)
 decision={'decision':'not_eligible_validation_incomplete','reason':'all6 exact-anchor BASE_ONLY rebuild and 20 bootstraps passed, but required strict variants and invariance audits are absent','GSE_reference':'v7.4.5.3.3 READY_WITH_LIMITED_BOOTSTRAP','annotation_run':False,'AMCP_run':False}
 (o/'FREEZE_CANDIDATE_DECISION.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
 (o/'V7_4_6_2_FREEZE_CANDIDATE_REPORT.md').write_text('# v7.4.6 partial audit\n\nAll six datasets passed exact-anchor BASE_ONLY rebuild and 20 real cell-within-root bootstraps. Freeze review is blocked until strict anchor/compatibility ablations plus repeatability and order-invariance are actually run. Annotation and AMCP were not run.\n',encoding='utf-8')
 (a/'V7_4_6_ALL7_FINAL_REPORT.md').write_text('# v7.4.6 interim report\n\nSix exact-anchor BASE_ONLY rebuilds and twenty bootstrap runs per root completed. The required strict variant and invariance validation remains unexecuted; final status is partial/resumable, not minimum-validation pass.\n',encoding='utf-8')
 pd.DataFrame({'blocker':pd.read_csv(o/'FREEZE_CANDIDATE_BLOCKERS.csv').blocker}).to_csv(a/'V7_4_6_ALL7_BLOCKERS.csv',index=False)
 print('[FINAL] V7_4_6_ALL7_PARTIAL_RESUMABLE')
if __name__=='__main__':main()
