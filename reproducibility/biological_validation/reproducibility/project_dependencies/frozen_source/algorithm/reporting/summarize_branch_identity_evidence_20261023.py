"""Join original enrichment, raw-cell attribution and identity-restricted tests."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Identity_conditioned_branch_evidence_20261023'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'

def main():
    attr=pd.read_csv(OUT/'FULL_PROGRAM_TRANSCRIPT_ATTRIBUTION.csv')
    tests=pd.read_csv(OUT/'IDENTITY_RESTRICTED_PROGRAM_TRENDS.csv')
    old=pd.read_csv(P8/'P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv')
    support=pd.read_csv(OUT/'ALL_BRANCH_SUPPORT_COUNTS.csv')
    choices=[('R0_b0','Hallmark_2020::G2-M Checkpoint'),('R0_b1','external_curated::NAIVE_MEMORY_T'),
      ('R1_b0','Hallmark_2020::Hypoxia'),('R1_b1','Hallmark_2020::IL-6/JAK/STAT3 Signaling'),
      ('R1_b2','external_curated::PROLIFERATION'),('R2_b0','Hallmark_2020::G2-M Checkpoint'),('R2_b1','external_curated::B_CELL')]
    rows=[]
    for branch,program in choices:
        sub=attr.loc[attr.branch_id.eq(branch)&attr.score_id.eq(program)]
        prev=old.loc[old.branch_id.eq(branch)&old.score_id.eq(program)]
        cur=tests.loc[tests.branch_id.eq(branch)&tests.score_id.eq(program)&tests.identity_group.eq('T_cells')]
        ss=support.loc[support.branch_id.eq(branch)&support.identity_group.eq('T_cells')].iloc[0]
        top=sub.nlargest(3,'transcript_fraction')
        rows.append({'root_id':branch[:2],'branch_id':branch,'representative_program':program,
          'P8_original_rho':prev.spearman_rho.iloc[0] if len(prev) else None,
          'P8_original_q':prev.spatial_block_permutation_q.iloc[0] if len(prev) else None,
          'T_cell_transcript_fraction':sub.loc[sub.published_cell_type.isin(['CD4+_T_Cells','CD8+_T_Cells']),'transcript_fraction'].sum(),
          'B_cell_transcript_fraction':sub.loc[sub.published_cell_type.eq('B_Cells'),'transcript_fraction'].sum(),
          'top_transcript_contributors':'; '.join(f'{r.published_cell_type}:{r.transcript_fraction:.4f}' for r in top.itertuples()),
          'n_original_metacells':int(ss.n_original),'n_T_restricted_metacells':int(ss.n_eligible),
          'T_restricted_test_status':'tested' if len(cur) else 'insufficient_metacells',
          'T_restricted_partial_rho':cur.partial_rank_rho.iloc[0] if len(cur) else None,
          'T_restricted_q_all_tests':cur.q_all_tests.iloc[0] if len(cur) else None,
          'qualified_T_state_association':bool(cur.qualified_state_association.iloc[0]) if len(cur) else False})
    pd.DataFrame(rows).to_csv(OUT/'SEVEN_BRANCH_EVIDENCE_SUMMARY.csv',index=False)
    stages=pd.read_csv(BIO/'BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv')
    fractions=[]
    for keys,g in stages.groupby(['root_id','branch_id','stage']):
        fractions.append(dict(zip(['root_id','branch_id','stage'],keys))|{
          'n_cells':int(g.n_cells.iloc[0]),'T_cell_fraction':g.loc[g.published_cell_type.isin(['CD4+_T_Cells','CD8+_T_Cells']),'fraction'].sum(),
          'Stromal_fraction':g.loc[g.published_cell_type.eq('Stromal'),'fraction'].sum(),
          'Myeloid_DC_fraction':g.loc[g.published_cell_type.isin(['Macrophages_1','Macrophages_2','IRF7+_DCs','LAMP3+_DCs']),'fraction'].sum(),
          'B_cell_fraction':g.loc[g.published_cell_type.eq('B_Cells'),'fraction'].sum(),
          'Tumor_fraction':g.loc[g.published_cell_type.isin(['Invasive_Tumor','Prolif_Invasive_Tumor','DCIS_1','DCIS_2']),'fraction'].sum()})
    pd.DataFrame(fractions).to_csv(OUT/'BRANCH_STAGE_OBSERVED_IDENTITIES.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
