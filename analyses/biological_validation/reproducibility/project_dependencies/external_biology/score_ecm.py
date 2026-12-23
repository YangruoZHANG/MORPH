"""Compare frozen stromal ECM order with GEO TGF-beta activation contrasts."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from normalize_temporal import soft_samples, symbols
from score_bulk import correlation, interval


def run(root, seed=20261121):
    folder = root/'data/external_references'
    meta = soft_samples(folder/'GSE110021_family.soft.gz')
    units = meta.title.str.extract(r'^D(?P<day>1|20)_(?P<treatment>noTGFb|TGFb)_(?P<replicate>[123])$')
    assert len(meta) == 12 and units.notna().all().all()
    meta = meta.join(units)
    source = folder/'GSE110021_counts.voom.annot.txt.gz'
    table = pd.read_csv(source, sep='\t')
    sample_cols = [c for c in table if re.fullmatch(r'D\d+-(?:no)?TGFb-[123]_S\d+_L00[1-4]', c)]
    assert len(sample_cols) == 48
    expression = symbols(table[['GeneSymbol', *sample_cols]], 'GeneSymbol')
    values = {}
    for gsm, row in meta.iterrows():
        columns = [c for c in sample_cols if c.startswith(row.title.replace('_', '-')+'_')]
        assert len(columns) == 4, gsm
        values[gsm] = expression[columns].mean(axis=1)
    samples = pd.DataFrame(values).dropna()
    meta['normalization'] = 'Submitter voom values; mean across four lanes per library'
    meta.to_csv(root/'data/metadata_GSE110021.tsv', sep='\t')
    samples.to_parquet(root/'data/expression_GSE110021.parquet')
    morph = pd.read_csv(root/'data/target_gene_effects.csv')
    panel = pd.read_csv(root/'data/target_programmes.csv')
    records, genes = [], []
    rng = np.random.default_rng(seed)
    for cohort in ['R0-b0', 'R2-b1']:
        target = morph.loc[morph.cohort.eq(cohort)&morph.count_view.eq('Nuclear')].set_index('gene_symbol')
        markers = panel.loc[panel.cohort.eq(cohort)&panel.program_name.eq('ECM'), 'gene_symbol']
        shared = markers[markers.isin(samples.index)].tolist()
        for day, frame in meta.groupby('day'):
            ctrl = samples.loc[shared, frame.index[frame.treatment.eq('noTGFb')]].to_numpy().T
            tgfb = samples.loc[shared, frame.index[frame.treatment.eq('TGFb')]].to_numpy().T
            assert len(ctrl) == len(tgfb) == 3
            scale = np.vstack([ctrl, tgfb]).std(axis=0)
            use = scale > 0
            ref = np.divide(tgfb.mean(axis=0)-ctrl.mean(axis=0), scale, out=np.zeros(len(shared)), where=use)
            x = target.loc[shared, 'effect_late_minus_early'].to_numpy()
            use &= (x != 0) & (ref != 0)
            n = int(use.sum())
            match = (np.sign(x) == np.sign(ref)) & use
            sim = np.array([(tgfb[rng.integers(0, 3, 3)].mean(axis=0)-ctrl[rng.integers(0, 3, 3)].mean(axis=0))[use] / scale[use]
                            for _ in range(2000)])
            rho_lo, rho_hi = interval([correlation(x[use], row) for row in sim])
            lo, hi = interval(100*(np.sign(sim) == np.sign(x[use])).mean(axis=1)) if n else [np.nan]*2
            records.append(dict(reference_id='GSE110021', reference_type='activation_contrast', cohort=cohort,
                                day=int(day), n_control_libraries=3, n_treated_libraries=3, n_cell_lines=1,
                                n_shared_genes=len(shared), n_evaluable=n, n_concordant=int(match.sum()),
                                direction_concordance_percent=100*match.sum()/n if n else np.nan,
                                direction_ci_low=lo, direction_ci_high=hi,
                                effect_spearman_rho=correlation(x[use],ref[use]), effect_spearman_ci_low=rho_lo,
                                effect_spearman_ci_high=rho_hi, status='DESCRIPTIVE_ONE_CELL_LINE'))
            genes.append(pd.DataFrame(dict(cohort=cohort, day=int(day), gene_symbol=shared, morph_effect=x,
                                           reference_effect=ref, evaluable=use, concordant=match)))
    out = root/'metrics/GSE110021'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out/'ecm_activation_concordance.csv', index=False)
    pd.concat(genes).to_csv(out/'ecm_activation_by_gene.csv', index=False)
    print('GSE110021', samples.shape, '12 samples after averaging lanes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    run(args.root, args.seed)
