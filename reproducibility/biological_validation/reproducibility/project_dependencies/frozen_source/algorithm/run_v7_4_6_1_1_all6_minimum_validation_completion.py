"""v7.4.6.1.1 preflight: freeze inherited GSE rules and audit baseline completeness."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

DS=["GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
EXPECTED="f9c0197ddfb5932c0e0ac1716ca2a1db87ff4fd7508861307b0cb5aeb8b7fb31"
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--project-root',type=Path,default=Path('.'));a=ap.parse_args();p=a.project_root.resolve();out=p/'outputs'/'tme_v7_4_6_1_1_all6_minimum_validation_completion'
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 for x in [out,out/'checkpoints',out/'logs',out/'status',out/'hashes',out/'resource',out/'summaries']:x.mkdir(parents=True,exist_ok=True)
 g=p/'outputs'/'tme_v7_4_5_3_3_gse_readiness_state_reconciliation';cfg=p/'outputs'/'tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration'/'FROZEN_PRE_GSE_EDGE_GATE_CONFIG.json';base=p/'outputs'/'tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild'
 csha=sha(cfg);co=json.loads(cfg.read_text())
 rules={'source_gse_readiness':str(g.relative_to(p)),'frozen_config_sha256':csha,'selected_rule':co.get('selected_rule'),'numerical_zero_tolerance':1e-12,'solver_relative_residual_tolerance':1e-10,'repeatability_max_abs_tolerance':1e-10,'repeatability_mean_abs_tolerance':1e-12,'bootstrap_minimum_valid_runs_per_root':20,'bootstrap_stability_median_U_node_jaccard_threshold':0.50,'anchor_sensitivity_rule':'UNDEFINED','compatibility_sensitivity_rule':'UNDEFINED','component_matching_rule':'Hungarian maximum node-set Jaccard; canonical hash tie-break','readiness_rule':'GSE READY_WITH_LIMITED_BOOTSTRAP; all minimum gates pass','undefined_fields_not_gates':True}
 if csha!=EXPECTED or co.get('selected_rule')!='BASE_ONLY':raise RuntimeError('frozen GSE configuration mismatch')
 (out/'ALL6_INHERITED_GSE_VALIDATION_RULES.json').write_text(json.dumps(rules,indent=2),encoding='utf-8');(out/'ALL6_INHERITED_GSE_VALIDATION_RULES.sha256').write_text(sha(out/'ALL6_INHERITED_GSE_VALIDATION_RULES.json')+'\n')
 protected=[]
 for name in ['tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild','tme_v7_4_5_1_gse_cluster_boundary_markov_refactor','tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration','tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild','tme_v7_4_5_3_3_gse_readiness_state_reconciliation','tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild','tme_v7_4_3_5_component_local_origin_all7']:
  d=p/'outputs'/name
  if d.exists():
   for f in d.rglob('*'):
    if f.is_file():protected.append({'output':name,'file':str(f.relative_to(d)),'sha256':sha(f)})
 pd.DataFrame(protected).to_csv(out/'PROTECTED_OUTPUT_HASH_BEFORE.csv',index=False)
 required=['ROOT_ANCHOR_SETS','BOUNDARY_MATRIX','H_BY_NODE','U_BY_NODE','A_RAW_BY_NODE','A_SHARP_BY_NODE','MARKOV_COMPONENT_SOLVER_AUDIT','BASE_ONLY_EDGE_AUDIT','COMPONENT_DETAIL','COMPONENT_MST_SUMMARY']
 status=[]
 for ds in DS:
  d=base/ds;rows=[]
  for stem in required:
   hits=list(d.glob(f'{ds}_{stem}.*'));rows.append({'artifact':stem,'present':bool(hits),'path':str(hits[0].relative_to(p)) if hits else '','status':'PRESENT' if hits else 'MISSING_RECONSTRUCTABLE_FROM_FORMAL_BASELINE'})
  pd.DataFrame(rows).to_csv(out/ds/f'{ds}_BASELINE_OUTPUT_COMPLETENESS.csv',index=False) if (out/ds).mkdir(exist_ok=True) is None else None
  fp={'dataset':ds,'baseline_status':json.loads((base/'status'/f'{ds}_STATUS.json').read_text()),'files':{r['artifact']:r['path'] for r in rows if r['present']}}
  (out/ds/f'{ds}_BASELINE_INPUT_FINGERPRINT.json').write_text(json.dumps(fp,indent=2),encoding='utf-8');status.append({'dataset':ds,'baseline_complete':all(r['present'] for r in rows),'next_step':'strict_variants_pending'})
 pd.DataFrame(status).to_csv(out/'summaries'/'V7_4_6_1_1_DATASET_STATUS.csv',index=False);(out/'status'/'MINIMUM_VALIDATION_PIPELINE_STATUS.json').write_text(json.dumps({'state':'PREFLIGHT_PASS_STRICT_VARIANTS_PENDING','datasets':status},indent=2));print('[FINAL] V7_4_6_1_1_PARTIAL_RESUMABLE')
if __name__=='__main__':main()
