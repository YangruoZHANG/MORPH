"""Assemble audit-ready outputs exclusively from completed analyses."""
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from normalize_temporal import soft_samples
from run_all import REFERENCES, sha


def finalize(root):
    data = root/'data'
    cache = data/'external_references'
    details, rows, refs, status, controls = [], [], [], [], []
    for accession, (name, gsm, subjects, stages, kind) in REFERENCES.items():
        base = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:-3]}nnn/{accession}'
        category = 'soft' if name.endswith('.soft.gz') else 'suppl'
        names = {name: f'{base}/{category}/{name}', f'{accession}_family.soft.gz': f'{base}/soft/{accession}_family.soft.gz'}
        if accession == 'GSE194123':
            meta = soft_samples(cache/'GSE194123_family.soft.gz')
            names.update({v.rsplit('/',1)[-1]:v.replace('ftp:', 'https:',1) for v in meta.supplementary_file_1})
        if accession == 'GSE3893':
            for gpl in ['GPL96','GPL570']:
                matrix = f'GSE3893-{gpl}_series_matrix.txt.gz'
                names[matrix] = f'{base}/matrix/{matrix}'
                names[f'{gpl}.annot.gz'] = f'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/{gpl}/annot/{gpl}.annot.gz'
        numerical = list(data.glob(f'expression_{accession}*.parquet'))
        shapes = [pd.read_parquet(p).shape for p in numerical]
        for filename, url in names.items():
            path = cache/filename
            present = path.is_file()
            refs.append(dict(reference_id=accession, reference_type=kind, url=url,
                             geo_series_gsm=gsm, geo_subjects=subjects, geo_labels=stages,
                             normalized_table_shapes=str(shapes), sample_overlap='UNVERIFIED',
                             status='DOWNLOADED' if present else 'DOWNLOAD_BLOCKED',
                             path=path.relative_to(root).as_posix() if present else '',
                             date_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat() if present else '',
                             size_bytes=path.stat().st_size if present else None,
                             sha256=sha(path) if present else '',
                             usage='Public GEO processed data. Check submitter terms for redistribution.',
                             command=f'curl -fLsS -o {filename} {url}'))
        if kind == 'temporal':
            folder = root/'metrics'/accession
            frame = pd.read_csv(folder/'temporal_concordance_summary.csv')
            gene = pd.read_csv(folder/'temporal_concordance_by_gene.csv')
            for record in frame.itertuples(index=False):
                matching = gene.loc[gene.target_programme.eq(record.target_programme)]
                assert matching.concordant.sum() == record.n_concordant
                assert matching.evaluable.sum() == record.n_evaluable
                assert np.isclose(100*record.n_concordant/record.n_evaluable, record.direction_concordance_percent)
            details.append(gene)
            rows.append(frame)
            controls.append(frame[['reference_id','target_programme','negative_control_score','reversed_morph_concordance_percent']])
            status.append((accession, 'COMPLETE_DESCRIPTIVE', 'Fixed marker programme below 10 informative genes, report as descriptive'))
        elif accession == 'GSE176078':
            status.append((accession, 'NOT_RUN', 'GEO count-and-annotation archive transfer incomplete; curl 28, 9,391,599 / 558,829,202 bytes on documented retry'))
            meta = soft_samples(cache/f'{accession}_family.soft.gz')
            meta.to_csv(data/f'metadata_{accession}.tsv', sep='\t')
        elif accession == 'GSE110021':
            status.append((accession, 'COMPLETE_DESCRIPTIVE', 'One WI-38 cell line; three libraries per arm, not three patient donors'))
        elif accession == 'GSE3893':
            path = root/'metrics/GSE3893/pathology_paired_concordance.csv'
            result = pd.read_csv(path)
            n = result.iloc[0].n_matched_patients
            status.append((accession, 'COMPLETE_DESCRIPTIVE' if n == 9 else 'PARTIAL_DESCRIPTIVE',
                           f'{n} unique tumour pairs with verified probe mappings'))
    pd.DataFrame(refs).to_csv(root/'02_REFERENCE_PROVENANCE.tsv', sep='\t', index=False)
    pd.DataFrame(status, columns=['reference_id','status','limitation']).to_csv(root/'analysis_status.tsv', sep='\t', index=False)
    summary = pd.concat(rows)
    summary.to_csv(root/'metrics/temporal_concordance_summary.csv',index=False)
    pd.concat(details).to_csv(root/'metrics/temporal_concordance_by_gene.csv',index=False)
    pd.concat(controls).to_csv(root/'metrics/negative_controls.csv',index=False)
    panels = pd.read_csv(data/'target_programmes.csv')
    overlap = []
    for ref in ['GSE219011','GSE194123','GSE110021','GSE3893']:
        matrices = list(data.glob(f'expression_{ref}*.parquet'))
        measured = set.intersection(*(set(pd.read_parquet(p).index) for p in matrices))
        for (cohort, panel), frame in panels.groupby(['cohort','program_name'],sort=True):
            available = sorted(set(frame.loc[frame.member_flag,'gene_symbol']) & measured)
            missing = sorted(set(frame.gene_symbol) - set(available))
            overlap.append((ref,cohort,panel,len(frame),len(available),';'.join(available),';'.join(missing)))
    pd.DataFrame(overlap, columns=['reference_id','cohort','programme','n_original','n_shared','shared_genes','not_shared_genes']).to_csv(
        root/'03_GENE_OVERLAP.tsv',sep='\t',index=False)
    reference_trends = []
    for accession in ['GSE219011', 'GSE194123']:
        expr = pd.read_parquet(data/f'expression_{accession}.parquet')
        metadata = pd.read_csv(data/f'metadata_{accession}.tsv',sep='\t',index_col=0).loc[expr.columns]
        by_subject = expr.T.groupby([metadata.subject,metadata.stage]).mean()
        by_day = by_subject.groupby(level='stage').mean()
        long = by_day.rename_axis(columns='gene_symbol').stack().rename('expression_mean').reset_index()
        long['n_subjects'] = long.stage.map(by_subject.groupby(level='stage').size())
        reference_trends.append(long.assign(reference_id=accession,expression_scale=metadata.normalization.iloc[0]))
    pd.concat(reference_trends).to_csv(data/'reference_gene_trends.csv', index=False)
    print('PASS: all temporal denominators, sign counts and proportions recomputed from per-gene results')


if __name__ == '__main__':
    finalize(Path(sys.argv[1]))
