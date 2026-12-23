"""Transparent extra views derived solely from the frozen result tables."""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np
import networkx as nx

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score_results as score

def main():
    out=HERE/'analysis';case=pd.read_csv(out/'per_case_metrics.csv');structures=pd.read_csv(out/'topology_per_case_metrics.csv')
    rows=[]
    b=case[(case.experiment=='B')&case.scenario.isin(['promotion_signature','inhibition_signature'])]
    for (scenario,strength,arm),group in b.groupby(['scenario','signature_effect','arm']):
        for metric in ['recall','collision_recall','conditional_signature_recall','collision_precision','branch_accuracy','signature_branch_accuracy']:
            lo,hi=score.bootstrap(group[metric],metric,926140005)
            rows.append(dict(scenario=scenario,signature_effect=strength,arm=arm,metric=metric,mean=group[metric].mean(),ci_low=lo,ci_high=hi,n_valid=group[metric].notna().sum(),n_planned=10))
    pd.DataFrame(rows).to_csv(out/'B_signature_strength_results.csv',index=False)
    structures['correct_swap_rate']=structures['swap_precision']
    structures['wrong_swap_rate']=structures['wrong_added_edges']/structures['added_edges'].replace(0,np.nan)
    structures.to_csv(out/'topology_per_case_metrics_with_rates.csv',index=False)
    abstain=structures[structures.should_abstain.astype(str).str.lower().eq('true')]
    grouped=abstain.groupby('method').agg(n_cases=('case_id','size'),n_modified=('false_modification','sum'),false_modification_rate=('false_modification','mean')).reset_index()
    grouped.to_csv(out/'C_should_abstain_modification_rates.csv',index=False)
    all_states=[]
    for directory in sorted((HERE/'formal').glob('C_*')):
        original=pd.read_csv(directory/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
        truth=pd.read_csv(directory/'event/truth_tree.csv')
        true_depth={}
        for root,part in original.groupby('root_id'):
            anchor=int(part.loc[part.is_root.astype(str).str.lower().eq('true'),'node_id'].iloc[0]);g=nx.Graph(truth.loc[truth.root_id==root,['source','target']].itertuples(index=False,name=None));true_depth.update(nx.single_source_shortest_path_length(g,anchor))
        for path in sorted((directory/'refinement').glob('*_edges.csv')):
            edges=pd.read_csv(path);frame=original[['root_id','node_id','unit_id','pseudotime']].rename(columns={'pseudotime':'fixed_input_pseudotime'}).copy();depth={}
            for root,part in original.groupby('root_id'):
                anchor=int(part.loc[part.is_root.astype(str).str.lower().eq('true'),'node_id'].iloc[0]);g=nx.Graph(edges.loc[edges.root_id==root,['source','target']].itertuples(index=False,name=None));depth.update(nx.single_source_shortest_path_length(g,anchor))
            frame['graph_distance_pseudotime']=frame.node_id.map(depth);frame['truth_graph_distance_pseudotime']=frame.node_id.map(true_depth);frame['case_id']=directory.name;frame['method']=path.stem.removesuffix('_edges').replace('_',' ')
            all_states.append(frame)
    if all_states:pd.concat(all_states,ignore_index=True).to_csv(out/'C_per_state_pseudotime_definitions.csv',index=False)
    # Copy the exact per-scale hypothesis and signature gates into a convenient
    # cross-case audit without replacing the original native files.
    gates=[]
    for directory in sorted((HERE/'formal').glob('B_*')):
        for arm in ['full','no_env']:
            for scale in ['scale065','scale080']:
                file=directory/'predictions'/arm/scale/'PHASE_B_CMI_E_EVIDENCE.csv'
                if file.exists():
                    frame=pd.read_csv(file);frame['case_id']=directory.name;frame['arm']=arm;frame['scale']=scale;gates.append(frame)
    if gates:pd.concat(gates,ignore_index=True).to_csv(out/'B_all_native_gate_and_localization_records.csv',index=False)
    print('Derived signature-strength, should-abstain, state-pseudotime and per-scale gate audits from saved outputs.')

if __name__=='__main__':main()
