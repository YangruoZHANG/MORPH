"""Prepare inspected scientific evidence and existing figure crops for PPT notes."""
from pathlib import Path
import sys,json,ast,re
import numpy as np
import pandas as pd
import networkx as nx
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Figures_1_4_explained_20261021'
BUILD=OUT/'_build'
sys.path.insert(0,str(ROOT/'algorithm/visualization'))
import preview_angular_all_roots_dualspace_breast as base
import preview_spatial_corridor_biology_all_roots as local

def main():
    assets=BUILD/'assets';assets.mkdir(parents=True,exist_ok=True)
    paths,_,_=base.load_formal_paths()
    pt=pd.read_csv(base.DIRECTION/'NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv')
    raw=base.load_cells();positions=raw.groupby('node_id')[['spatial_1','spatial_2']].mean()
    audit={};cropped={}
    crops={'C13':(65,145,2775,1930),'C00':(65,145,2775,1710),'C21':(65,145,2775,2180)}
    for key,p in paths.items():
        calls=pd.read_csv(local.OUT/f'{key}_node_program_scores.csv').set_index('node_id')
        times=pt[pt.root_cluster.eq(key)&pt.component_id.eq(p['component'])].set_index('node_id').constrained_pseudotime
        labels=[r[0] for r in local.PROGRAMS[key]]+['Unresolved']
        routes=[]
        for k in local.TERMINALS[key]:
            tip=p['terminals'][k];route=nx.shortest_path(p['graph'],p['hub'],tip)
            thirds=[]
            for part in np.array_split(np.asarray(route),3):
                counts=calls.loc[part,'color_class'].value_counts()
                thirds.append({'n_nodes':len(part),'counts':{labels[int(i)]:int(n) for i,n in counts.items()},
                               'mean_tau':float(times.loc[part].mean())})
            routes.append({'terminal_index':k,'tip_node':tip,'tip_program':labels[int(calls.loc[tip,'color_class'])],
                           'tip_tau':float(times[tip]),'n_nodes':len(route),'thirds':thirds,
                           'tip_spatial':positions.loc[tip].tolist()})
        audit[key]={'anchor':p['hub'],'anchor_program':labels[int(calls.loc[p['hub'],'color_class'])],
                    'programs':local.PROGRAMS[key],'routes':routes,
                    'background':pd.read_csv(local.OUT/f'{key}_local_label_counts.csv').to_dict('records')}
        dest=assets/f'Fig1C_{key}.png'
        with Image.open(local.OUT/f'xenium_breast_{key}_local_spatial_biology.png') as im:im.crop(crops[key]).save(dest)
        cropped[f'Fig1C_{key}']=str(dest)
    # Retain the complete comparison D strip including scope and arrow notes.
    newfig=ROOT/'outputs/Figure1_external_spatial_D_preview_20261021/Figure1_ABCD_external_spatial_D_preview.png'
    with Image.open(newfig) as im:im.crop((0,1900,1920,2620)).save(assets/'Fig1D_comparison.png')
    cropped['Fig1D_comparison']=str(assets/'Fig1D_comparison.png')
    f4=json.loads((ROOT/'outputs/Figures_1_4_editable_PPTX/_build/figure4_manifest.json').read_text(encoding='utf-8'))
    for key,a in f4['assets'].items():cropped[f'Fig4_{key}']=a['path']
    p8=ROOT/'outputs/NicheForest_current_frozen_complete_package_20260812/results/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
    # Execute only named pure source functions; never execute the old plotting script.
    original=Path('C:/Users/22741/AppData/Local/Temp/make_biological_interpretation_sci_v2.py').read_text(encoding='utf-8')
    ns={'np':np,'pd':pd,'re':re}
    wanted={'pretty_score','primary_module','secondary_module','build_step_story','build_chord_links'}
    for node in ast.parse(original).body:
        if isinstance(node,ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<provided-pure-functions>','exec'),ns)
    data=[pd.read_csv(p8/f) for f in ['P8_STEP_ASSIGNMENTS.csv','P8_STEP_FUNCTIONAL_SCORES.csv','P8_BRANCH_SIGNATURE_CONTRASTS.csv','P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv','P8_SECONDARY_PATHWAY_TESTS.csv']]
    story=ns['build_step_story'](*data);links=ns['build_chord_links'](data[-1])
    story.to_csv(BUILD/'figure4_step_story_evidence.csv',index=False)
    links.to_csv(BUILD/'figure4_circos_link_evidence.csv',index=False)
    root_nodes=pd.read_csv(ROOT/'outputs/NicheForest_current_frozen_complete_package_20260812/figures/four_figure_self_test_20260816/SOURCE_DATA_Figure2_T0_nodes.csv')
    fig4roots=root_nodes[root_nodes.is_root.astype(str).str.lower().eq('true')][['root_id','node_id','unit_id']].to_dict('records')
    evidence={'fig1_roots':audit,'fig4_steps':story.to_dict('records'),'fig4_links':links.to_dict('records'),
              'fig4_root_anchors':fig4roots,'assets':cropped,'new_figure1':str(newfig)}
    (BUILD/'evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print('Prepared real figure assets and source evidence')

if __name__=='__main__':main()
