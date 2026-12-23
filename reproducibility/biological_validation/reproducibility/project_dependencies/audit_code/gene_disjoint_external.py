"""Score existing real target-excluded orders with the supplied effect/scoring code."""
from pathlib import Path
import sys,hashlib,subprocess
import pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121';RB=BASE/'r1_gene_disjoint_robustness';CODE=BASE/'cross_method_benchmark/code'
sys.path.insert(0,str(CODE));from score_external_comparison import METHODS,MARKERS,score_ref

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    assert digest(RB/'LOCKED_PROTOCOL.json')==(RB/'LOCKED_PROTOCOL.sha256').read_text().strip()
    feature=pd.read_csv(RB/'feature_roster.csv').set_index('gene_symbol');assert feature.loc[MARKERS,'is_held_out'].all() and not feature.loc[MARKERS,'used_for_fit'].any()
    data=pd.read_csv(RB/'unthinned_state_results.csv');allmetrics=[];allgenes=[];hashes=[]
    refs={acc:pd.read_csv(CODE/f'reference/{acc}_all_measured_effects.csv') for acc in ['GSE219011','GSE194123']}
    alias=pd.read_csv(OUT/'GSE194123_alias_corrected_gene_effects.csv');value=alias[(alias.panel=='Secretory')&(alias.gene_symbol=='TENT5C')].reference_effect.iloc[0]
    if refs['GSE194123'].gene_symbol.eq('TENT5C').any():refs['GSE194123'].loc[refs['GSE194123'].gene_symbol.eq('TENT5C'),'reference_effect']=value
    else:refs['GSE194123']=pd.concat([refs['GSE194123'],pd.DataFrame([dict(gene_symbol='TENT5C',reference_effect=value)])],ignore_index=True)
    assert refs['GSE194123'].gene_symbol.eq('TENT5C').sum()==1
    for view,n in [('WholeCell',429),('Nuclear',384)]:
        d=data[data.view==view];orders=d[['node_id',*METHODS]].melt(id_vars='node_id',var_name='method',value_name='pseudotime').rename(columns={'node_id':'state_id'}).assign(cohort='R1-b0')
        dest=OUT/'existing_gene_disjoint_refit_matching'/view;dest.mkdir(parents=True,exist_ok=True);orders.to_csv(dest/'method_state_orders.csv',index=False)
        command=[sys.executable,str(CODE/'build_method_effects.py'),'--states',str(BASE/'data/target_states.parquet'),'--state-expression',str(BASE/'data/state_expression_Nuclear.npz'),'--orders',str(dest/'method_state_orders.csv'),'--output',str(dest/'method_effects.csv'),'--audit',str(dest/'method_coverage_audit.csv')]
        subprocess.run(command,check=True)
        audit=pd.read_csv(dest/'method_coverage_audit.csv');assert audit.n_states_common.eq(n).all()
        effects=pd.read_csv(dest/'method_effects.csv')
        for acc,ref in refs.items():
            for panel in ['Secretory','all_measured_intersection']:
                su,ge=score_ref(effects,ref,acc,panel);allmetrics.append(su.assign(fitting_view=view,evaluation_view='Nuclear',n_common_states=n,n_offered_states=439,coverage=n/439,gene_disjoint=True,reference_alias_policy='GSE194123 FAM46C-to-TENT5C corrected; GSE219011 unchanged'));allgenes.append(ge.assign(fitting_view=view))
        for p in sorted((RB/'fits'/view/'full').glob('*')):
            if p.is_file():hashes.append(dict(fitting_view=view,path=str(p.relative_to(REPO)),bytes=p.stat().st_size,sha256=digest(p)))
    pd.concat(allmetrics).to_csv(OUT/'GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv',index=False);pd.concat(allgenes).to_csv(OUT/'GENE_DISJOINT_BCELL_EXTERNAL_GENE_EFFECTS.csv',index=False);pd.DataFrame(hashes).to_csv(OUT/'GENE_DISJOINT_SOURCE_FOREST_HASHES.csv',index=False)
    print(pd.concat(allmetrics).query("panel=='Secretory'")[[ 'reference_id','fitting_view','method','n_evaluable','n_concordant','effect_spearman_rho']].to_string(index=False))

if __name__=='__main__':main()
