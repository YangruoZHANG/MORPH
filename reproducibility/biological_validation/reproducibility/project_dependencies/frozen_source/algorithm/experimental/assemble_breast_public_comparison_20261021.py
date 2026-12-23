"""Plot frozen NicheForest routes with the public cohort's shared annotations.

This is a descriptive projection comparison, not an accuracy benchmark.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_breast_public_trajectories_20261021 as run
base=run.base; local=run.local; OUT=run.OUT

def main():
    print('Preparing common-scale frozen NicheForest projections',flush=True)
    raw=ad.read_h5ad(base.PROJECT/'NicheForest_v7_4_6_all7_reproduction_bundle/data/raw_h5ad/xenium_breast.h5ad')
    mapping=pd.read_csv(base.FORMAL_DATA/'cell_to_metacell.csv').set_index('cell_name')
    mapping.index=mapping.index.astype(str)
    domains=pd.read_csv(base.FORMAL_DATA/'biological_node_domains.csv').set_index('node_name')
    ids=mapping.reindex(raw.obs_names.astype(str)).metacell_id.map(domains.node_id).to_numpy(int)
    raw.obs['node_id']=ids
    raw.obs['compartment']=mapping.reindex(raw.obs_names.astype(str)).metacell_id.map(domains.major_compartment).to_numpy(str)
    totals=np.asarray(raw.X.sum(axis=1)).ravel()
    raw.X=(sparse.diags(1e4/np.maximum(totals,1))@raw.X).tocsr().astype(np.float32)
    raw.X.data=np.log1p(raw.X.data)
    n=int(ids.max())+1
    agg=sparse.csr_matrix((np.ones(len(ids)),(ids,np.arange(len(ids)))),shape=(n,len(ids)))
    count=np.asarray(agg.sum(axis=1)).ravel()
    agg=sparse.diags(1/np.maximum(count,1))@agg
    nodes=ad.AnnData(X=agg@raw.X,var=raw.var.copy())
    nodes.obs_names=[f'MC{i:04d}' for i in range(n)]
    nodes.obs['node_id']=np.arange(n)
    nodes.obsm['spatial']=agg@np.asarray(raw.obsm['spatial'])
    # Re-render public trajectories from cached inference; no method is refit.
    for cohort_name,key,comp in [('epithelial','C13','tumor_epithelial'),('lymphoid','C00','lymphoid')]:
        folder=OUT/cohort_name
        cached=folder/'public_inference.h5ad'
        if not cached.exists():continue
        a=ad.read_h5ad(cached)
        cohort=raw[raw.obs.compartment.eq(comp)].copy()
        for method in ['CellRank','PAGA+DPT','Palantir']:
            safe=method.replace('+','_');edge_file=folder/f'{safe}_path_edges.csv'
            if not edge_file.exists():continue
            edges=pd.read_csv(edge_file)
            data=pd.read_csv(folder/f'{safe}_cells.csv')
            detail=json.loads((folder/f'{safe}_display.json').read_text(encoding='utf-8'))
            routes=[]
            for _,part in edges.groupby('path_id',sort=True):
                part=part.sort_values('order');routes.append([int(part.iloc[0].u)]+part.v.astype(int).tolist())
            result=dict(paths=routes,root=a.obs_names.get_loc(str(detail['root_cell'])),time=data.pseudotime.to_numpy(float),adapter=detail['adapter'])
            run.plot_and_export(a,key,method,result,cohort,folder)
    paths,_,_=base.load_formal_paths()
    pt=pd.read_csv(base.DIRECTION/'NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv')
    summaries=[]
    for root in base.ROOTS:
        folder=OUT/('epithelial' if root=='C13' else 'lymphoid')
        folder.mkdir(exist_ok=True)
        cohort=raw[raw.obs.compartment.eq('tumor_epithelial' if root=='C13' else 'lymphoid')].copy()
        p=paths[root]
        routes=[run.nx.shortest_path(p['graph'],p['hub'],p['terminals'][i]) for i in local.TERMINALS[root]]
        times=pt[pt.root_cluster.eq(root)&pt.component_id.eq(p['component'])].set_index('node_id').constrained_pseudotime
        tau=np.full(n,np.nan);tau[times.index.to_numpy(int)]=times.to_numpy(float)
        result=dict(paths=routes,root=p['hub'],time=tau,
                    adapter='original frozen Fig1C selected root-to-tip routes; no re-inference')
        # C00 and C21 have the same marker sets. Use C00 colors for every lymphoid
        # panel so a color has exactly the same meaning across methods.
        key='C13' if root=='C13' else 'C00'
        summaries.append(run.plot_and_export(nodes,key,f'NicheForest {root}',result,cohort,folder))
    pd.DataFrame(summaries).to_csv(OUT/'nicheforest_display_diagnostics.csv',index=False)
    # All panels below are complete generated panels, not a changed trajectory.
    panels=[('epithelial','NicheForest C13'),('epithelial','CellRank'),('epithelial','PAGA+DPT'),('epithelial','Palantir'),
            ('lymphoid','NicheForest C00'),('lymphoid','NicheForest C21'),('lymphoid','CellRank'),('lymphoid','PAGA+DPT'),('lymphoid','Palantir')]
    valid=[(folder,method,OUT/folder/(method.replace('+','_')+'_spatial.png')) for folder,method in panels]
    valid=[row for row in valid if row[2].exists()]
    if not valid:return
    fig,axes=plt.subplots(2,5,figsize=(25,12))
    for ax in axes.flat:ax.axis('off')
    places={('epithelial','NicheForest C13'):(0,0),('epithelial','CellRank'):(0,2),('epithelial','PAGA+DPT'):(0,3),('epithelial','Palantir'):(0,4),
            ('lymphoid','NicheForest C00'):(1,0),('lymphoid','NicheForest C21'):(1,1),('lymphoid','CellRank'):(1,2),('lymphoid','PAGA+DPT'):(1,3),('lymphoid','Palantir'):(1,4)}
    for folder,method,path in valid:
        ax=axes[places[folder,method]];ax.imshow(mpimg.imread(path));ax.axis('off')
    axes[0,1].text(.1,.6,'Upper row: epithelial cohort\nLower row: lymphoid cohort\n\nBlack: displayed state paths\nColor: nearby marker programs\n\nPAGA and Palantir use\nthe CellRank-derived root.',transform=axes[0,1].transAxes,fontsize=11,color='#586675',va='center')
    fig.subplots_adjust(left=.01,right=.99,top=.97,bottom=.045,wspace=.015,hspace=.035)
    fig.text(.02,.985,'Exploratory spatial projection comparison | independent CellRank rooting',fontsize=15,fontweight='bold',va='top')
    fig.text(.02,.016,'Public methods: fixed 1,800 raw cells per cohort. NicheForest: frozen metacell routes. Same raw-cell marker background normalization. Not a lineage-accuracy test.',fontsize=10)
    fig.savefig(OUT/'Breast_public_methods_spatial_comparison.png',dpi=180)
    fig.savefig(OUT/'Breast_public_methods_spatial_comparison.pdf',dpi=250)
    plt.close(fig)
    for cohort_name in ['epithelial','lymphoid']:
        subset=[r for r in valid if r[0]==cohort_name]
        fig,axes=plt.subplots(2,2 if cohort_name=='epithelial' else 3,figsize=(14 if cohort_name=='epithelial' else 20,11))
        for ax in axes.flat:ax.axis('off')
        for ax,(_,method,path) in zip(axes.flat,subset):ax.imshow(mpimg.imread(path))
        fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98,wspace=.02,hspace=.02)
        fig.savefig(OUT/f'{cohort_name}_method_comparison.png',dpi=180)
        plt.close(fig)
    print('DONE comparison panels',len(valid),flush=True)

if __name__=='__main__':main()
