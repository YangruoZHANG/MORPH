"""Recompute pathway-panel trends from identity-restricted raw-cell pseudobulks.

This is a new validation analysis on a fixed P6 tree, not a successor tree.
No change to the source root finder, tree or benchmark is made here.
"""
from pathlib import Path
import os,json,hashlib
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata,spearmanr
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Identity_conditioned_branch_evidence_20261023'
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
SEED=202610235
PROTOCOL={
 'purpose':'Separate identity-restricted expression trends from mixed-metacell composition on the fixed P6 tree',
 'tree':'P6 unchanged, exact roots MC1011/MC0241/MC2015; original branch memberships and pseudotime',
 'identity_groups':{'T_cells':['CD4+_T_Cells','CD8+_T_Cells'],'CD4_T':['CD4+_T_Cells'],'CD8_T':['CD8+_T_Cells']},
 'exclusions':'Hybrid and unlabelled cells are excluded from identity-restricted pseudobulks, retained in attribution denominator',
 'pseudobulk':'Sum raw counts within original metacell and selected identity; log1p(CP10K) across the 313-gene panel',
 'minimum_cells_per_pseudobulk':3,'minimum_metacells_per_branch':20,
 'programs':'All existing primary external_curated/Hallmark panels with >=3 leave-branch-HVG-out measured genes; no favorable program selection',
 'score':'Mean per-gene z score across all eligible original metacells in each identity group; original P8 scores retained separately',
 'adjustment':'Partial rank correlation controlling log identity-cell count, log total selected-cell panel counts, selected identity fraction, spatial x/y; combined T also controls CD8 fraction',
 'spatial_permutation':'999 fixed-seed permutations of residualized pseudotime within 2x2 coordinate median blocks; each permutation reprojected off nuisance design',
 'multiple_testing':'BH across every valid identity-group/branch/program test in this audit',
 'sensitivity':'At least half of original metacell cells must have selected identity; conditional partial-rank sign checked with >=20 metacells',
 'gene_robustness':'Leave each measured program gene out; fraction retaining the partial-rank sign',
 'replication':'One section, overlapping panels and shared metacells; no independent biological replication or causal lineage validation',
 'promotion':'No automatic tree promotion; failed or underpowered tests reported in full',
 'seed':SEED}

def bh(p):
    p=np.asarray(p,float);idx=np.argsort(p);q=np.empty(len(p));q[idx]=np.minimum.accumulate((p[idx]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)

def residual(v,w):return v-w@np.linalg.lstsq(w,v,rcond=None)[0]
def design(g,combined):
    fields=['log_cells','log_counts','identity_fraction','spatial_x','spatial_y']
    if combined:fields.append('CD8_fraction')
    v=np.column_stack([rankdata(g[k].to_numpy()) for k in fields])
    return np.column_stack([np.ones(len(g)),(v-v.mean(0))/np.maximum(v.std(0),1)])
def partial(tau,score,w):
    a=residual(rankdata(tau),w);b=residual(rankdata(score,axis=0),w)
    return a@b/np.maximum(np.linalg.norm(a)*np.linalg.norm(b,axis=0),1e-12)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pp=OUT/'PROTOCOL.json'
    if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
    else:pp.write_text(json.dumps(PROTOCOL,indent=2),encoding='utf-8')
    print('Protocol SHA256',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
    raw=ad.read_h5ad(P6/'relation_input/event/synthetic.h5ad')
    cells=pd.read_csv(BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
    assert np.array_equal(raw.obs_names.astype(str).str.replace('CELL_','',regex=False),cells.cell_name)
    nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    assert nodes.unit_id.nunique()==883 and len(nodes)==977
    nmeta=int(cells.metacell_index.max())+1;mid=cells.metacell_index.to_numpy(int)
    x=raw.X.tocsr() if sparse.issparse(raw.X) else sparse.csr_matrix(raw.X)
    mapping=sparse.csr_matrix((np.ones(len(cells)),(mid,np.arange(len(cells)))),shape=(nmeta,len(cells)))
    total=np.bincount(mid,minlength=nmeta);counts_all=(mapping@x).toarray()
    meta=pd.read_csv(BIO/'ALL_METACELL_MARKER_PROGRAMS.csv').set_index('node_id').reindex(range(nmeta))
    catalog=pd.read_csv(P8/'P8_INDEPENDENT_VS_POSTHOC_EVIDENCE.csv')
    catalog=catalog.loc[catalog.family.isin(['external_curated','Hallmark_2020'])&catalog.n_independent_genes.ge(3)].copy()
    catalog['score_id']=catalog.family+'::'+catalog.gene_set
    assert len(catalog)==43
    programs={row.score_id:[raw.var_names.get_loc(g) for g in row.independent_genes.split(';') if g in raw.var_names] for row in catalog.itertuples()}
    catalog.to_csv(OUT/'PROGRAM_CATALOG.csv',index=False)
    cd8=np.bincount(mid,weights=cells.published_cell_type.eq('CD8+_T_Cells'),minlength=nmeta)
    allcoords=cells[['spatial_x','spatial_y']].to_numpy(float)
    tumor=cells.published_cell_type.isin(['Invasive_Tumor','Prolif_Invasive_Tumor','DCIS_1','DCIS_2']).to_numpy()
    tree=cKDTree(allcoords);near=tree.query_ball_point(meta[['spatial_x','spatial_y']].to_numpy(float),100)
    tumor_context=np.asarray([tumor[j].mean() if len(j) else np.nan for j in near])
    # Full attribution, including every published identity and hybrid category.
    attr=[]
    for (r,b),nd in nodes.groupby(['root_id','branch_id']):
        mask=cells.metacell_index.isin(nd.node_id).to_numpy()
        for label,inds in cells.loc[mask].groupby('published_cell_type').groups.items():
            sums=np.asarray(x[np.asarray(inds)].sum(0)).ravel()
            for program,genes in programs.items():
                attr.append({'root_id':r,'branch_id':b,'score_id':program,'published_cell_type':label,'n_cells':len(inds),'program_transcript_sum':float(sums[genes].sum())})
    attr=pd.DataFrame(attr)
    attr['transcript_fraction']=attr.program_transcript_sum/attr.groupby(['root_id','branch_id','score_id']).program_transcript_sum.transform('sum').replace(0,np.nan)
    attr.to_csv(OUT/'FULL_PROGRAM_TRANSCRIPT_ATTRIBUTION.csv',index=False)
    p8old=pd.read_csv(P8/'P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv')
    outcomes=[];status=[];scoreframes=[]
    for group,types in PROTOCOL['identity_groups'].items():
        select=cells.published_cell_type.isin(types).to_numpy()
        sums=(mapping[:,select]@x[select]).toarray()
        ncell=np.bincount(mid,weights=select,minlength=nmeta)
        panel=sums.sum(1)
        lognorm=np.log1p(sums/np.maximum(panel[:,None],1)*1e4)
        eligible=ncell>=3
        z=(lognorm-lognorm[eligible].mean(0))/np.maximum(lognorm[eligible].std(0),1e-8)
        scores=np.column_stack([z[:,genes].mean(1) for genes in programs.values()])
        info=pd.DataFrame({'node_id':range(nmeta),'n_identity_cells':ncell,'log_cells':np.log1p(ncell),'log_counts':np.log1p(panel),
            'identity_fraction':ncell/np.maximum(total,1),'CD8_fraction':cd8/np.maximum(ncell,1),
            'spatial_x':meta.spatial_x,'spatial_y':meta.spatial_y,'tumor_context':tumor_context})
        info.to_csv(OUT/f'{group}_PSEUDOBULK_COUNTS.csv',index=False)
        sf=pd.DataFrame(scores,columns=list(programs));sf.insert(0,'node_id',range(nmeta));sf['identity_group']=group
        scoreframes.append(sf.loc[eligible])
        for (r,b),nd in nodes.groupby(['root_id','branch_id']):
            ids=nd.node_id.to_numpy(int);ids=ids[eligible[ids]]
            print(group,r,b,'eligible',len(ids),'/',len(nd),flush=True)
            status.append({'identity_group':group,'root_id':r,'branch_id':b,'n_original':len(nd),'n_eligible':len(ids),'testable':len(ids)>=20})
            if len(ids)<20:continue
            g=info.iloc[ids];tau=nd.set_index('node_id').pseudotime.reindex(ids).to_numpy()
            w=design(g,group=='T_cells');a=residual(rankdata(tau),w)
            if np.linalg.norm(a)<1e-8:continue
            rr=residual(rankdata(scores[ids],axis=0),w)
            den=np.maximum(np.linalg.norm(rr,axis=0),1e-12)
            rho=(a/np.linalg.norm(a))@rr/den
            block=(g.spatial_x.to_numpy()>g.spatial_x.median()).astype(int)*2+(g.spatial_y.to_numpy()>g.spatial_y.median()).astype(int)
            rng=np.random.default_rng(SEED+len(outcomes));perm=np.empty((999,len(ids)))
            for k in range(999):
                order=np.arange(len(ids))
                for blockid in np.unique(block):
                    ix=np.flatnonzero(block==blockid);order[ix]=rng.permutation(ix)
                perm[k]=a[order]
            perm=residual(perm.T,w).T;perm/=np.maximum(np.linalg.norm(perm,axis=1,keepdims=True),1e-12)
            null=perm@rr/den
            p=(1+(np.abs(null)>=np.abs(rho)).sum(0))/1000
            strict=g.identity_fraction.to_numpy()>=.5
            rawrho=np.asarray([spearmanr(tau,scores[ids,j]).statistic for j in range(len(programs))])
            for j,(program,genes) in enumerate(programs.items()):
                loo=np.column_stack([z[np.ix_(ids,[g for g in genes if g!=drop])].mean(1) for drop in genes])
                lr=partial(tau,loo,w)
                purerho=np.nan
                if strict.sum()>=20:
                    wg=design(g.loc[strict],group=='T_cells')
                    purerho=float(partial(tau[strict],scores[ids[strict],j:j+1],wg)[0])
                old=p8old.loc[p8old.root_id.eq(r)&p8old.branch_id.eq(b)&p8old.score_id.eq(program)]
                outcomes.append({'identity_group':group,'root_id':r,'branch_id':b,'score_id':program,'n_metacells':len(ids),
                    'n_raw_identity_cells':int(ncell[ids].sum()),'unadjusted_spearman':float(rawrho[j]),
                    'partial_rank_rho':float(rho[j]),'spatial_permutation_p':float(p[j]),
                    'leave_one_gene_out_sign_fraction':float(np.mean(np.sign(lr)==np.sign(rho[j]))),
                    'n_identity_fraction_ge_0_5':int(strict.sum()),'purity_sensitivity_rho':purerho,
                    'original_P8_rho':float(old.spearman_rho.iloc[0]) if len(old) else np.nan,
                    'original_P8_q':float(old.spatial_block_permutation_q.iloc[0]) if len(old) else np.nan,
                    'n_measured_genes':len(genes)})
    results=pd.DataFrame(outcomes);results['q_all_tests']=bh(results.spatial_permutation_p)
    results['qualified_state_association']=results.q_all_tests.le(.1)&results.partial_rank_rho.abs().ge(.3)&results.leave_one_gene_out_sign_fraction.ge(.8)
    results.to_csv(OUT/'IDENTITY_RESTRICTED_PROGRAM_TRENDS.csv',index=False)
    pd.DataFrame(status).to_csv(OUT/'ALL_BRANCH_SUPPORT_COUNTS.csv',index=False)
    pd.concat(scoreframes,ignore_index=True).to_csv(OUT/'IDENTITY_RESTRICTED_PROGRAM_SCORES.csv',index=False)
    source={'P6_nodes_sha256':hashlib.sha256((P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv').read_bytes()).hexdigest(),
        'P6_edges_sha256':hashlib.sha256((P6/'phase_d/M6_TFINAL_PRUNED.csv').read_bytes()).hexdigest(),
        'protocol_sha256':hashlib.sha256(pp.read_bytes()).hexdigest(),'programs':43,'tests':len(results),
        'qualified_tests':int(results.qualified_state_association.sum()),'tree_promoted':False}
    (OUT/'RUN_SUMMARY.json').write_text(json.dumps(source,indent=2),encoding='utf-8')
    print(source,flush=True)
    print(results.loc[results.qualified_state_association].sort_values('q_all_tests').to_string(index=False),flush=True)

if __name__=='__main__':main()
