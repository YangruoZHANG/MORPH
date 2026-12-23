"""Paired GSE3893 tumour contrasts with one contribution per tumour."""
import argparse
import csv
import gzip
from pathlib import Path
import re

import numpy as np
import pandas as pd

from score_bulk import correlation, interval


def matrix(path):
    metadata = {}
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith('!Sample_'):
                fields = next(csv.reader([line.rstrip('\r\n')], delimiter='\t'))
                metadata[fields[0].removeprefix('!Sample_')] = fields[1:]
        data = pd.read_csv(stream, sep='\t', comment='!', index_col=0)
    labels = pd.DataFrame(metadata).set_index('geo_accession').loc[data.columns]
    chosen = labels.description.str.extract(r'^(?P<subject>[TH]\d+)-(?P<stage>IDC|DCIS)$')
    assert chosen.notna().all().all() and labels.data_processing.eq('RMAExpress').all()
    return data, labels.join(chosen)


def platform_mapping(path):
    with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('!platform_table_begin'):
                break
        probes = pd.read_csv(stream, sep='\t', comment='!', dtype=str, low_memory=False)
    symbol = probes['Gene symbol'].str.strip().str.upper()
    unambiguous = symbol.str.fullmatch(r'[A-Z0-9][A-Z0-9_.-]*', na=False)
    return pd.Series(symbol[unambiguous].to_numpy(), index=probes.loc[unambiguous, 'ID'])


def run(root, seed=20261121):
    folder = root/'data/external_references'
    states = pd.read_parquet(root/'data/target_states.parquet')
    states = states.loc[states.cohort.eq('R2-b0') & states.count_view.eq('Nuclear')]
    dcis = states.loc[states.published_cell_type.isin(['DCIS_1','DCIS_2'])]
    invasive = states.loc[states.published_cell_type.isin(['Invasive_Tumor','Prolif_Invasive_Tumor'])]
    assert len(dcis) == 4144 and len(invasive) == 4154
    assert dcis.stage.eq(0).all() and invasive.stage.eq(1).all()
    with np.load(root/'data/state_expression_Nuclear.npz', allow_pickle=False) as state_counts:
        x = state_counts['expression']
        target = pd.Series(x[invasive.state_id].mean(axis=0)-x[dcis.state_id].mean(axis=0), index=state_counts['genes'])
    panels = pd.read_csv(root/'data/target_programmes.csv')
    genes = panels.loc[panels.cohort.eq('R2-b0') & panels.program_name.eq('Lipid'), 'gene_symbol'].tolist()
    matrices, sample_meta = {}, []
    for platform in ['GPL96', 'GPL570']:
        if not (folder/f'{platform}.annot.gz').is_file():
            print(f'{platform}: NOT_RUN, official probe annotation unavailable', flush=True)
            continue
        data, meta = matrix(folder/f'GSE3893-{platform}_series_matrix.txt.gz')
        mapping = platform_mapping(folder/f'{platform}.annot.gz')
        usable = data.index.intersection(mapping.index)
        normalized = data.loc[usable].groupby(mapping.loc[usable]).median()
        normalized.to_parquet(root/f'data/expression_GSE3893_{platform}.parquet')
        records = {}
        for patient, labels in meta.groupby('subject'):
            assert len(labels) == 2 and set(labels.stage) == {'DCIS','IDC'}
            ids = dict(zip(labels.stage, labels.index))
            records[patient] = normalized[ids['IDC']]-normalized[ids['DCIS']]
        matrices[platform] = pd.DataFrame.from_dict(records, orient='index')
        sample_meta.append(meta.assign(normalization='Submitter RMAExpress; median of unambiguous gene probes'))
    pd.concat(sample_meta).to_csv(root/'data/metadata_GSE3893.tsv', sep='\t')
    # Use the smaller common array for repeated tumours, then use the larger array
    # only for additional tumours. The second platform alone is a sensitivity arm.
    small = matrices['GPL96']
    if 'GPL570' in matrices:
        large = matrices['GPL570']
        combined = pd.concat([small, large.loc[~large.index.isin(small.index)]], join='inner')
        assert len(combined) == 9 and combined.index.is_unique
        analyses = [('one_platform_per_tumour', combined), ('GPL570_only_sensitivity', large)]
    else:
        combined = small
        assert len(combined) == 5 and combined.index.is_unique
        analyses = [('GPL96_only_GPL570_annotation_missing', combined)]
    rng = np.random.default_rng(seed)
    rows, details = [], []
    for name, effects in analyses:
        shared = [g for g in genes if g in effects and effects[g].notna().all()]
        values = effects[shared].to_numpy()
        x = target.loc[shared].to_numpy()
        y = values.mean(axis=0)
        mask = (x != 0) & (y != 0)
        match = (np.sign(x) == np.sign(y)) & mask
        k, n = int(match.sum()), int(mask.sum())
        draws = [values[rng.integers(0,len(values),len(values))][:,mask].mean(axis=0) for _ in range(2000)]
        lo, hi = interval([100*np.mean(np.sign(x[mask]) == np.sign(d)) for d in draws]) if n else [np.nan]*2
        rl,rh = interval([correlation(x[mask],d) for d in draws])
        rows.append(dict(reference_id='GSE3893', reference_type='pathology_paired', cohort='R2-b0',
                         platform_policy=name, n_matched_patients=len(values), stage_pair='IDC minus DCIS',
                         n_morph_dcis_states=len(dcis), n_morph_invasive_states=len(invasive),
                         gene_overlap_n=len(shared), n_evaluable=n, n_concordant=k,
                         direction_concordance_percent=100*k/n if n else np.nan,
                         direction_ci_low=lo, direction_ci_high=hi, paired_effect_rho=correlation(x[mask],y[mask]),
                         effect_spearman_ci_low=rl, effect_spearman_ci_high=rh,
                         status='DESCRIPTIVE_PATHOLOGY_PRIOR', source_of_stage_prior='Frozen v70 published epithelial labels; invasive includes proliferating invasive'))
        details.append(pd.DataFrame(dict(platform_policy=name,gene_symbol=shared,morph_effect=x,reference_effect=y,evaluable=mask,concordant=match)))
    out = root/'metrics/GSE3893'
    out.mkdir(parents=True,exist_ok=True)
    combined.to_csv(out/'patient_level_effects.csv')
    pd.DataFrame(rows).to_csv(out/'pathology_paired_concordance.csv',index=False)
    pd.concat(details).to_csv(out/'pathology_by_gene.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    run(args.root, args.seed)
