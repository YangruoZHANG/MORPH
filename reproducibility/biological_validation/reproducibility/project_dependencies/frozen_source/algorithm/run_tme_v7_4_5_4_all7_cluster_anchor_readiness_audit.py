#!/usr/bin/env python3
"""v7.4.5.4: read-only all7 exact cluster-anchor readiness audit."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import anndata as ad
import pandas as pd

DATASETS=["GSE","GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
def sha(p):
 h=hashlib.sha256();
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def protected(project, exclude=None):
 return [p for p in (project/"outputs").iterdir() if p.is_dir() and p.resolve()!=exclude and (p.name.startswith("tme_v7_4_3_5") or p.name.startswith("tme_v7_4_4_") or p.name.startswith("tme_v7_4_5_"))]
def snap(ds,dst):
 rows=[]
 for d in ds:
  for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"protected_output":d.name,"relative_file":str(p.relative_to(d)),"sha256":sha(p)})
 out=pd.DataFrame(rows);out.to_csv(dst,index=False);return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--output-root",type=Path,default=Path("outputs")/"tme_v7_4_5_4_all7_cluster_anchor_readiness_audit");a=ap.parse_args();project=a.project_root.resolve();out=a.output_root if a.output_root.is_absolute() else project/a.output_root
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True);before=snap(protected(project,out.resolve()),out/"PROTECTED_OUTPUT_HASH_BEFORE.csv")
 selected=pd.read_csv(project/"data"/"选择的root"/"selected_roots_all_datasets.csv")
 entity=[];maprows=[];align=[];ready=[];proxy=[]
 for ds in DATASETS:
  roots=selected.loc[selected.dataset==ds,"root_id"].astype(str).tolist();cp=project/"data"/"cluster_mappings"/f"{ds}_cell_cluster_mapping.csv";hp=project/"data"/"原始数据"/f"{ds}.h5ad";mp=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/ds/"cell_to_metacell_mapping.csv"
  root_entity=bool(roots) and all(x.startswith("C") for x in roots);entity.append({"dataset":ds,"has_AMCP_selected_roots":bool(roots),"selected_root_clusters":"|".join(roots),"selected_root_count":len(roots),"root_entity":"cell_cluster" if root_entity else "root_entity_semantics_unresolved","AMCP_method_version":"AMCP cluster historical table; exact version metadata only recovered for GSE"})
  if not cp.exists() or not hp.exists() or not mp.exists():
   maprows.append({"dataset":ds,"mapping_exists":cp.exists(),"mapping_cell_count":"","cluster_count":""});align.append({"dataset":ds,"alignment_status":"missing_input"});ready.append({"dataset":ds,"status":"missing_cell_cluster_mapping" if not cp.exists() else "missing_metacell_assignment","ready_for_v7_4_5_1_5_2":False});proxy.append({"dataset":ds,"historical_proxy_dependency":"unknown_not_run"});continue
  cm=pd.read_csv(cp,dtype=str);mm=pd.read_csv(mp,dtype=str);h=ad.read_h5ad(hp,backed="r");ids=set(h.obs_names.astype(str));h.file.close();cs=set(cm.cell.astype(str));ms=set(mm.cell_name.astype(str));ok=ids==cs==ms and cm.cell.is_unique and mm.cell_name.is_unique
  counts=cm.cluster.astype(str).value_counts();anchors=[]
  if ok and root_entity:
   z=cm[["cell","cluster"]].merge(mm[["cell_name","metacell_id"]],left_on="cell",right_on="cell_name",validate="one_to_one")
   for r in roots:
    q=z[z.cluster==r];n=q.metacell_id.nunique();anchors.append(n)
  maprows.append({"dataset":ds,"mapping_exists":True,"mapping_cell_count":len(cm),"cluster_count":cm.cluster.nunique(),"all_root_labels_present":all(r in counts.index for r in roots)})
  align.append({"dataset":ds,"h5ad_cells":len(ids),"cluster_mapping_cells":len(cs),"metacell_assignment_cells":len(ms),"cell_universe_exact":ok,"cluster_ids_unique":cm.cell.is_unique,"metacell_ids_unique":mm.cell_name.is_unique,"alignment_status":"exact" if ok else "cell_universe_mismatch"})
  status="ready_for_exact_cluster_anchor_rebuild" if ok and root_entity and all(a>0 for a in anchors) else ("cell_universe_mismatch" if not ok else "root_entity_semantics_unresolved")
  ready.append({"dataset":ds,"status":status,"ready_for_v7_4_5_1_5_2":status=="ready_for_exact_cluster_anchor_rebuild","n_selected_roots":len(roots),"anchors_per_root":"|".join(map(str,anchors)),"anchor_weights_would_sum_to_one":bool(ok and root_entity),"shared_anchors":"not_materialized_readiness_only"})
  proxy.append({"dataset":ds,"historical_proxy_dependency":"not_assessed_for_runtime; no non-GSE rebuild run"})
 pd.DataFrame(entity).to_csv(out/"ALL7_AMCP_ROOT_ENTITY_AUDIT.csv",index=False);pd.DataFrame(maprows).to_csv(out/"ALL7_CELL_CLUSTER_MAPPING_AUDIT.csv",index=False);pd.DataFrame(align).to_csv(out/"ALL7_CELL_METACELL_ALIGNMENT_AUDIT.csv",index=False);pd.DataFrame(ready).to_csv(out/"ALL7_CLUSTER_ANCHOR_READINESS.csv",index=False);pd.DataFrame(proxy).to_csv(out/"ALL7_HISTORICAL_PROXY_DEPENDENCY.csv",index=False);pd.DataFrame(ready).to_csv(out/"ALL7_READINESS_SUMMARY.csv",index=False)
 (out/"ALL7_READINESS_FINAL_REPORT.md").write_text("# All7 readiness\n\nThis phase is read-only: it does not run Markov, structure rebuild, annotation or AMCP for any non-GSE dataset. Readiness means exact input availability only, not a biological conclusion.\n",encoding="utf-8")
 after=snap(protected(project,out.resolve()),out/"PROTECTED_OUTPUT_HASH_AFTER.csv");cmp=before.merge(after,on=["protected_output","relative_file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
 if not cmp.unchanged.all():raise RuntimeError("protected hash changed")
 print("[PASS] ALL7_INPUTS_AUDITED\n[PASS] ROOT_ENTITY_SEMANTICS_AUDITED\n[PASS] CELL_CLUSTER_MAPPINGS_AUDITED\n[PASS] CELL_METACELL_ALIGNMENT_AUDITED\n[PASS] NO_NON_GSE_REBUILD_RUN\n[PASS] NO_ANNOTATION\n[PASS] PROTECTED_OUTPUTS_UNCHANGED\n[FINAL] ALL7_V7_4_5_4_READINESS_AUDIT_PASS")
if __name__=="__main__":main()
