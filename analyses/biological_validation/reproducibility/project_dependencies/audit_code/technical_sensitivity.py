"""Descriptive covariate sensitivity on unchanged frozen order, all three cohorts."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata,spearmanr
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(OUT));import run_audit as a

def main():
    p=a.P;core=pd.read_csv(p['core'],dtype={'cell_name':str});units=pd.read_csv(p['units']).set_index('node_id');op=sparse.load_npz(p['operator']).tocsr()
    area_path=REPO/'data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz'
    area=pd.read_csv(area_path,usecols=['cell_id','nucleus_area']).set_index('cell_id')
    area_state=np.asarray(op@np.log1p(area.loc[core.cell_name.astype(int),'nucleus_area'].to_numpy())).ravel()
    nuc=sparse.load_npz(p['nuclear']).tocsr()[core.raw_row]
    z=np.load(BASE/'data/state_expression_Nuclear.npz',allow_pickle=True);genes=pd.Index(z['genes'])
    meta=pd.read_parquet(BASE/'data/target_states.parquet');scores=pd.read_csv(p['fig6_program_scores']).set_index('node_id');rows=[];state=[];conf=[]
    for c,panel in a.PANELS.items():
        m=meta[(meta.cohort==c)&(meta.count_view=='Nuclear')];ids=m.state_id.to_numpy();j=genes.get_indexer(panel);v=z['expression'][ids][:,j];prog=((v-v.mean(0))/v.std(0)).mean(1)
        keep=np.flatnonzero(~genes.isin(panel));depth=np.maximum(np.asarray(nuc[:,keep].sum(1)).ravel(),1)
        mean_depth=np.asarray(op@np.log1p(depth)).ravel()
        cov=np.column_stack([mean_depth[ids],area_state[ids],np.log1p(units.loc[ids].n_raw_cells),units.loc[ids].spatial_x,units.loc[ids].spatial_y])
        design=np.column_stack([np.ones(len(ids)),np.apply_along_axis(rankdata,0,cov)])
        tau=m.tau0_rank01.to_numpy();tr=rankdata(tau);pr=rankdata(prog);tr-=design@np.linalg.lstsq(design,tr,rcond=None)[0];pr-=design@np.linalg.lstsq(design,pr,rcond=None)[0]
        rows.append(dict(cohort=c,n_states=len(ids),rho_unadjusted=spearmanr(tau,prog).statistic,rho_partial_frozen_order=np.corrcoef(tr,pr)[0,1],covariates='non-target nuclear depth;nucleus area;state mass;x;y',gene_disjoint_refit=False,status='EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE'))
        st=pd.DataFrame(cov,columns=['non_target_nuclear_depth','mean_log1p_nucleus_area','log1p_state_mass','spatial_x','spatial_y']);st['state_id']=ids;st['cohort']=c;st['programme']=prog;st['pseudotime_rank']=tau;state.append(st)
        for col in scores:
            if any(k in col.lower() for k in ['cycle','cycling','g2','e2f','stress','hypoxia','unfolded','p53']):conf.append(dict(cohort=c,confound_programme=col,rho_to_fixed_panel_score=spearmanr(prog,scores.loc[ids,col]).statistic,n_states=len(ids),independent_genes='not guaranteed; catalogue overlap retained'))
    pd.DataFrame(rows).to_csv(OUT/'technical_covariate_sensitivity.csv',index=False);pd.concat(state).to_csv(OUT/'technical_sensitivity_state_covariates.csv',index=False);pd.DataFrame(conf).to_csv(OUT/'cycling_stress_programme_associations.csv',index=False)
    hist=pd.read_csv(BASE/'r1_gene_disjoint_robustness/historical_morph_replay.csv');hist.to_csv(OUT/'retained_historical_gene_disjoint_replay.csv',index=False)
    methods=pd.read_csv(BASE/'r1_gene_disjoint_robustness/four_method_partial_spearman.csv');methods.to_csv(OUT/'retained_four_method_gene_disjoint_partial.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
