"""Read-only rescoring of archived predictions; only the fixed 630-cell example is fitted.

Figure contract: show conditional ordering gain together with topology limitations.
Asymmetric mixed-modality composite, 183 mm, editable PDF/SVG and PNG/TIFF.
All 240 locked seeds, dataset bootstrap (5000, seed 81000429), no seed selection.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,json,shutil,zipfile,argparse
from collections import Counter
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]
SRC=REPO/'outputs/independent_v70_multi_root_benchmark'
if not SRC.exists() or os.environ.get('MORPH_FIG3_USE_PACKAGE')=='1':
    SRC=OUT/'archive/independent_v70_multi_root_benchmark'
sys.path.insert(0,str(SRC))
# The archived runner resolves its frozen dependencies relative to simulations.REPO.
import simulations
if (OUT/'runtime/SUBMISSION_FINAL').exists():
    simulations.REPO=OUT/'runtime'
    simulations.FINAL=simulations.REPO/'SUBMISSION_FINAL'
import run_all as api
METRICS={'rho':'Pseudotime Spearman','branch_ari':'Branch ARI (shared program labels)',
 'topology_branch_ari':'Branch ARI (tree-derived)','edge_f1':'Projected milestone Edge F1',
 'coverage':'Coverage','shortcut_rate':'Shortcut rate','connectivity':'Connectivity'}
METHODS=['MORPH','Root-MSF']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def savecsv(frame,name):
    dest=OUT/name;dest.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(dest,index=False)

def rescore():
    roster=pd.read_csv(SRC/'02_SIMULATION_MANIFEST.csv').query("experiment=='A'")
    assert len(roster)==240 and roster.seed.nunique()==240
    assert roster.groupby('regime').size().eq(20).all() and roster.regime.nunique()==12
    archived=pd.read_csv(SRC/'results/all_runs_all_methods.csv')
    roots=[];cases=[];mismatches=[];audit=[]
    for c in roster.itertuples():
        d=SRC/'cases'/c.case
        nodes=pd.read_csv(d/'core_nodes.csv');edges=pd.read_csv(d/'core_edges.csv')
        units=pd.read_csv(d/'observed_units.csv');mapping=np.load(d/'unit_membership.npy')
        saved=np.load(d/'unit_scoring_truth.npz');t,b=saved['time'],saved['branch']
        _,_,mt=api.project(np.load(d/'truth_membership.npz'),mapping,len(units),d)
        graphs=[nx.DiGraph([(u,v) for u,v,_ in e]) for e in json.loads((d/'truth_topology.json').read_text())]
        source=json.loads((d/'supplied_roots.json').read_text())
        for r in range(c.K):
            rosters=[]
            for method in METHODS:
                n=nodes.query('root==@r and method==@method');e=edges.query('root==@r and method==@method')
                pred=dict(ids=n.node_id.to_numpy(int),tau=n.pseudotime.to_numpy(),
                  edges=list(e[['source','target']].itertuples(index=False,name=None)),
                  labels=dict(zip(n.node_id,n.branch)),topo_labels=dict(zip(n.node_id,n.topology_branch)))
                row=dict(case=c.case,regime=c.regime,seed=c.seed,root=r,method=method,
                  **api.stats(pred,mapping[source[r]],r,t,b),
                  **api.topology(pred,graphs[r],r,mapping[source[r]],mt,t,'A'))
                roots.append(row);rosters.append(set(n.node_id))
                g=sparse.load_npz(d/'v70_candidates.npz')
                assert all(g[int(u),int(v)]>0 for u,v in pred['edges'])
                forest=nx.Graph();forest.add_nodes_from(pred['ids']);forest.add_edges_from(pred['edges'])
                assert nx.is_forest(forest)
            assert rosters[0]==rosters[1]
        for method in METHODS:
            rr=pd.DataFrame([z for z in roots if z['case']==c.case and z['method']==method])
            nn=nodes.query('method==@method')
            row=dict(case=c.case,regime=c.regime,seed=c.seed,K=c.K,method=method,
              n_units=len(units),n_roots_scored=int(rr.rho.notna().sum()),
              **{k:rr[k].mean() for k in METRICS if k!='coverage'},
              coverage=nn.loc[np.isfinite(nn.pseudotime),'node_id'].nunique()/len(units))
            old=archived.query('case==@c.case and method==@method').iloc[0]
            for k in METRICS:
                if not np.isclose(row[k],old[k],atol=1e-10,equal_nan=True):
                    mismatches.append(dict(case=c.case,method=method,metric=k,new=row[k],old=old[k]))
            cases.append(row)
        audit.append(dict(case=c.case,seed=c.seed,K=c.K,shared_support=True,
            graph_sha256=sha(d/'v70_candidates.npz'),nodes_sha256=sha(d/'core_nodes.csv'),
            edges_sha256=sha(d/'core_edges.csv'),truth_sha256=sha(d/'unit_scoring_truth.npz')))
    savecsv(roster,'statistics/locked_roster_240.csv')
    savecsv(pd.DataFrame(roots),'statistics/recomputed_per_root.csv')
    frame=pd.DataFrame(cases);savecsv(frame,'statistics/recomputed_per_instance.csv')
    savecsv(pd.DataFrame(audit),'audit/paired_input_audit.csv')
    (OUT/'audit/rescore_audit.json').write_text(json.dumps(dict(cases=240,methods=2,
       fitted_instances=0,metric_values_checked=480*len(METRICS),mismatches=mismatches),indent=2))
    assert not mismatches,mismatches[:3]
    return frame

def summary(frame):
    records=[];paired=[]
    for metric in METRICS:
        m=frame.query("method=='MORPH'").set_index('case')
        base=frame.query("method=='Root-MSF'").set_index('case')
        p=m[['regime','seed']].copy();p['morph']=m[metric];p['root_msf']=base[metric]
        p['delta']=p.morph-p.root_msf;p['metric']=metric
        p=p.reset_index();paired.append(p)
        for regime,sub in [('ALL',p),*p.groupby('regime',sort=True)]:
            f=sub.dropna(subset=['delta']);n=len(f)
            rng=np.random.default_rng(81000429)
            if n:
                draws=rng.integers(n,size=(5000,n))
                lo,hi=np.quantile(f.delta.to_numpy()[draws].mean(1),[.025,.975])
                mlo,mhi=np.quantile(f.morph.to_numpy()[draws].mean(1),[.025,.975])
                blo,bhi=np.quantile(f.root_msf.to_numpy()[draws].mean(1),[.025,.975])
            else:lo=hi=mlo=mhi=blo=bhi=np.nan
            direction=-1 if metric=='shortcut_rate' else 1
            w=int((f.delta*direction>1e-12).sum());l=int((f.delta*direction< -1e-12).sum())
            records.append(dict(regime=regime,metric=metric,label=METRICS[metric],n_planned=len(sub),
              n_paired=n,n_unestimable=len(sub)-n,morph_mean=f.morph.mean(),root_msf_mean=f.root_msf.mean(),
              morph_ci_low=mlo,morph_ci_high=mhi,root_msf_ci_low=blo,root_msf_ci_high=bhi,
              paired_mean_difference=f.delta.mean(),ci_low=lo,ci_high=hi,median_delta=f.delta.median(),
              wins=w,ties=n-w-l,losses=l,better='lower' if direction<0 else 'higher',
              bootstrap_draws=5000,bootstrap_seed=81000429))
    savecsv(pd.concat(paired),'statistics/paired_differences.csv')
    s=pd.DataFrame(records);savecsv(s,'statistics/summary_all_and_12_regimes.csv')
    savecsv(s.query("regime=='ALL'"),'statistics/overall_summary.csv')
    savecsv(s.query("regime!='ALL'"),'statistics/12_regime_summary.csv')
    return s

def example():
    import anndata as ad
    dest=OUT/'example_630';dest.mkdir(exist_ok=True)
    ref=REPO/'SUBMISSION_FINAL/benchmark/Figure5_supplied_root_1000'
    source=ref/'outputs/NicheForest_current_frozen_complete_package_20260812/results/NicheForest_paper_frozen_candidate/P4_root_conditioned_benchmark/runs/sim_K2_sep'
    inp=source/'nicheforest_inputs/metacell_adata.h5ad'
    fixed=source/'nicheforest_run/generic_upstream_v1_exact_root/FIXED_ROOT_INPUT.csv'
    if not inp.exists():
        inp=dest/'original_630.h5ad';fixed=dest/'ORIGINAL_FIXED_ROOT_INPUT.csv'
    a=ad.read_h5ad(inp);assert a.n_obs==630
    f=pd.read_csv(fixed);assert f.root_anchor_id.tolist()==['MC0000','MC0280']
    rawroots=[int(x.removeprefix('MC')) for x in f.root_anchor_id]
    if inp!=dest/'original_630.h5ad':shutil.copy2(inp,dest/'original_630.h5ad')
    if fixed!=dest/'ORIGINAL_FIXED_ROOT_INPUT.csv':shutil.copy2(fixed,dest/'ORIGINAL_FIXED_ROOT_INPUT.csv')
    x=sparse.csr_matrix(a.X).toarray();xy=np.asarray(a.obsm['spatial'])
    units,mapping,roots,count,pc,old,g=api.observations(x,xy,rawroots,'A')
    items,prob=api.support(g,roots)
    units.to_csv(dest/'observed_units.csv',index=False);np.save(dest/'unit_membership.npy',mapping)
    sparse.save_npz(dest/'v70_candidates.npz',g);np.save(dest/'regional_probabilities.npy',prob)
    pct=a.uns['milestone_percentages'].copy()
    original_names=a.obs.source_cell_id.astype(str) if 'source_cell_id' in a.obs else a.obs_names.astype(str)
    names={str(v):i for i,v in enumerate(original_names)}
    pct['cell']=pct.cell_id.astype(str).map(names)
    assert pct.cell.notna().all()
    mn=a.uns['milestone_network'];truthroots=list(a.uns['roots'])
    globalg=nx.from_pandas_edgelist(mn,'from','to',create_using=nx.DiGraph())
    graphs=[globalg.subgraph({r}|nx.descendants(globalg,r)).copy() for r in truthroots]
    owner=a.obs.origin.astype(int).to_numpy();time=np.full((630,2),np.nan);branch=np.full((630,2),'',dtype='<U32')
    time[np.arange(630),owner]=a.uns['timecourse'];branch[np.arange(630),owner]=a.obs.branch.astype(str)
    np.savez_compressed(dest/'truth_membership.npz',time=time,branch=branch)
    msroot={u:r for r,gr in enumerate(graphs) for u in gr}
    savecsv(pd.DataFrame(dict(cell=pct.cell,root=pct.milestone_id.map(msroot),
         milestone=pct.milestone_id,probability=pct.percentage)),'example_630/truth_milestone_membership.csv')
    t,b,mt=api.project(dict(time=time,branch=branch),mapping,len(units),dest)
    ns=[];es=[];scores=[]
    for r,item in enumerate(items):
        labels,_=api.stable_hvg_kmeans(count,item['nodes'].tolist(),complexity_penalty=.10)
        for method in METHODS:
            pred=api.construct(g,item,msf=method=='Root-MSF');pred['labels']=labels
            scores.append(dict(root=r,method=method,**api.stats(pred,roots[r],r,t,b),
                **api.topology(pred,graphs[r],r,roots[r],mt,t,'A')))
            ns.extend(dict(root=r,method=method,node_id=int(u),pseudotime=float(v),
                branch=labels[u],topology_branch=pred['topo_labels'][u]) for u,v in zip(pred['ids'],pred['tau']))
            es.extend(dict(root=r,method=method,source=u,target=v) for u,v in pred['edges'])
    savecsv(pd.DataFrame(ns),'example_630/nodes.csv');savecsv(pd.DataFrame(es),'example_630/edges.csv')
    savecsv(pd.DataFrame(scores),'example_630/metrics.csv');savecsv(mn,'example_630/true_milestone_edges.csv')
    savecsv(pd.DataFrame(dict(raw_id=np.arange(630),cell_id=a.obs_names,origin=owner,
        pseudotime=a.uns['timecourse'],spatial_x=xy[:,0],spatial_y=xy[:,1],unit_id=mapping)),
        'example_630/raw_observations.csv')
    (dest/'PROVENANCE.json').write_text(json.dumps(dict(raw_cells=630,raw_roots=rawroots,
        original_h5ad_sha256=sha(inp),fixed_roots_sha256=sha(fixed),n_units=len(units),
        algorithm='Frozen v70 core, archived exact-single-source synthetic adapter',
        historical_predictions_reused=False,parameters_retuned=False),indent=2))
    return units,pd.DataFrame(ns),pd.DataFrame(es),a,mapping,roots

def figures(frame,s,ex):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    mpl.rcParams.update({'font.family':'Arial','font.size':6.7,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
    colors=['#24769B','#A2A8AE'];rootcols=['#B45A6B','#458DB0']
    figs=OUT/'figures';figs.mkdir(exist_ok=True)
    def save(fig,name,tiff=False):
        for fmt in ['pdf','svg','png']+(['tiff'] if tiff else []):
            fig.savefig(figs/f'{name}.{fmt}',dpi=350,facecolor='white')
        plt.close(fig)
    def comparison(ax,metric):
        sub=s.query('regime=="ALL" and metric==@metric').iloc[0]
        for j,method in enumerate(METHODS):
            d=frame.query('method==@method')[metric].dropna().to_numpy()
            jitter=np.random.default_rng(13).uniform(-.14,.14,len(d))
            ax.scatter(j+jitter,d,s=4,alpha=.25,c=colors[j],lw=0,rasterized=True)
            mu=sub.morph_mean if j==0 else sub.root_msf_mean
            low=sub.morph_ci_low if j==0 else sub.root_msf_ci_low
            high=sub.morph_ci_high if j==0 else sub.root_msf_ci_high
            ax.errorbar(j,mu,yerr=[[mu-low],[high-mu]],fmt='o',c=colors[j],ms=4,capsize=3)
        ax.set_xticks([0,1],METHODS,rotation=15);ax.set_ylabel(METRICS[metric])
        ax.set_title(f"Δ {sub.paired_mean_difference:+.3f} [{sub.ci_low:+.3f}, {sub.ci_high:+.3f}]\n"
           f"W/T/L {sub.wins}/{sub.ties}/{sub.losses}; n={sub.n_paired}",fontsize=6.4)
    units,nodes,edges,a,mapping,roots=ex;xy=np.asarray(a.obsm['spatial']);uxy=units[['spatial_x','spatial_y']].to_numpy()
    fig=plt.figure(figsize=(7.205,6.35),layout='constrained');gs=fig.add_gridspec(3,4,height_ratios=[1.35,1,1])
    ax=fig.add_subplot(gs[0,:2]);ax.scatter(*xy.T,c=np.array(rootcols)[a.obs.origin.astype(int)],s=4,lw=0,alpha=.6)
    ax.scatter(*xy[np.asarray([0,280])].T,marker='*',s=70,c='#263643',edgecolors='white',lw=.5,zorder=5)
    ax.set_title('a  Fixed two-root example · 630 measured cells',loc='left',fontweight='bold')
    ax.set(xlabel='Spatial x (simulation units)',ylabel='Spatial y (simulation units)');ax.set_aspect('equal')
    for j,method in enumerate(METHODS):
        ax=fig.add_subplot(gs[0,j+2]);ee=edges.query('method==@method')
        ax.scatter(*uxy.T,s=5,c='#D8DCE0',lw=0,zorder=0)
        for r in [0,1]:
            e=ee.query('root==@r');n=nodes.query('method==@method and root==@r')
            segments=uxy[e[['source','target']].to_numpy(int)]
            ax.add_collection(LineCollection(segments,colors=rootcols[r],lw=.5,alpha=.55))
            ax.scatter(*uxy[n.node_id.to_numpy(int)].T,s=6,c=rootcols[r],alpha=.7,lw=0)
        ax.scatter(*uxy[roots].T,marker='*',s=55,c='#263643',zorder=5)
        ax.autoscale();ax.set_aspect('equal');ax.set_title(f'{chr(98+j)}  {method}',loc='left',fontweight='bold')
        ax.text(.5,-.12,'R0: 1 state; R1: 65 states\nGray: outside retained support',transform=ax.transAxes,
            ha='center',va='top',fontsize=5.4)
        ax.set_xticks([]);ax.set_yticks([])
    for j,k in enumerate(['rho','topology_branch_ari','edge_f1','coverage']):
        ax=fig.add_subplot(gs[1,j]);comparison(ax,k)
        ax.text(-.16,1.16,chr(100+j),transform=ax.transAxes,fontweight='bold',fontsize=8)
    for j,k in enumerate(['rho','topology_branch_ari','edge_f1','coverage']):
        ax=fig.add_subplot(gs[2,j]);sub=s.query('regime!="ALL" and metric==@k').sort_values('regime')
        y=np.arange(12);ax.axvline(0,c='.7',lw=.6)
        ax.hlines(y,sub.ci_low,sub.ci_high,color=colors[0],lw=.8)
        ax.scatter(sub.paired_mean_difference,y,c=colors[0],s=10)
        ax.set_yticks(y,sub.regime if j==0 else ['']*12,fontsize=5.8);ax.invert_yaxis()
        ax.set_xlabel('MORPH − Root-MSF');ax.set_title(['Signed order','Tree-derived ARI','Projected Edge F1','Coverage'][j])
    fig.get_layout_engine().set(w_pad=.025,h_pad=.055,wspace=.07,hspace=.10)
    save(fig,'Figure3_v70_240',True)
    fig,axs=plt.subplots(2,4,figsize=(7.205,4.5),layout='constrained')
    for ax,k in zip(axs.ravel(),METRICS):comparison(ax,k)
    axs.ravel()[-1].axis('off');axs.ravel()[-1].text(0,.85,'240 independent seeds\n12 scenarios × 20\n239 estimable order pairs\n95% dataset bootstrap CI\n5,000 draws; fixed seed',va='top')
    save(fig,'overall_comparison')
    fig,axs=plt.subplots(2,4,figsize=(10.5,7),layout='constrained')
    for ax,k in zip(axs.ravel(),METRICS):
        sub=s.query('regime!="ALL" and metric==@k').sort_values('regime');y=np.arange(12)
        ax.axvline(0,c='.7',lw=.6);ax.hlines(y,sub.ci_low,sub.ci_high,color=colors[0])
        ax.scatter(sub.paired_mean_difference,y,c=colors[0],s=14)
        ax.set_yticks(y,sub.regime,fontsize=6);ax.invert_yaxis();ax.set_title(METRICS[k],fontsize=7)
        ax.set_xlabel('Paired difference (95% CI)')
    axs.ravel()[-1].axis('off');save(fig,'performance_by_12_scenarios')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--skip-example-fit',action='store_true')
    parser.add_argument('--reuse-statistics',action='store_true')
    parser.add_argument('--plots-from-saved',action='store_true');args=parser.parse_args()
    (OUT/'audit').mkdir(exist_ok=True)
    if args.reuse_statistics:
        frame=pd.read_csv(OUT/'statistics/recomputed_per_instance.csv')
        s=pd.read_csv(OUT/'statistics/summary_all_and_12_regimes.csv')
    else:frame=rescore();s=summary(frame)
    if not args.skip_example_fit:
        if args.plots_from_saved:
            import anndata as ad
            d=OUT/'example_630';u=pd.read_csv(d/'observed_units.csv');mapping=np.load(d/'unit_membership.npy')
            ex=(u,pd.read_csv(d/'nodes.csv'),pd.read_csv(d/'edges.csv'),ad.read_h5ad(d/'original_630.h5ad'),mapping,mapping[[0,280]])
        else:ex=example()
        figures(frame,s,ex)
    print(s.query('regime=="ALL"')[['metric','n_paired','morph_mean','root_msf_mean','paired_mean_difference','ci_low','ci_high','wins','ties','losses']].to_string(index=False),flush=True)

if __name__=='__main__':main()
