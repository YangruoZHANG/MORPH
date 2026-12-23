"""Map the two B-cell GEO releases to verified GSM, donor and elapsed day."""
import argparse
import gzip
import io
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


def soft_samples(file):
    samples = {}
    current = None
    with gzip.open(file, 'rt', encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('^'):
                current = line.partition(' = ')[2].strip() if line.startswith('^SAMPLE = ') else None
                if current:
                    samples[current] = {}
            if not current or not line.startswith('!Sample_') or ' = ' not in line:
                continue
            key, _, value = line.rstrip().partition(' = ')
            key = key.removeprefix('!Sample_')
            if key.startswith('characteristics_ch1'):
                field, _, label = value.partition(': ')
                samples[current][field] = label
            else:
                samples[current][key] = value
    return pd.DataFrame.from_dict(samples, orient='index').rename_axis('gsm')


def day(token):
    token = token.removeprefix('Day').removeprefix('D')
    if token.isdecimal():
        return float(token)
    if token == '0-30min':
        return 30/1440
    hours = re.fullmatch(r'0-(\d+)h(\d*)', token)
    if not hours:
        raise ValueError(f'Unknown GEO day label {token}')
    return (int(hours[1]) + int(hours[2] or 0)/60)/24


def symbols(frame, key):
    frame = frame.copy()
    frame[key] = frame[key].astype('string').str.strip().str.upper()
    return frame.loc[frame[key].notna() & frame[key].ne('')].groupby(key, sort=True).median(numeric_only=True)


def normalize(root, accession):
    folder = root/'data/external_references'
    meta = soft_samples(folder/f'{accession}_family.soft.gz')
    if accession == 'GSE219011':
        assert len(meta) == 22 and meta.donor.nunique() == 3
        meta['subject'] = meta.donor
        meta['stage'] = meta.time.map(day)
        columns = meta.title.str.removesuffix(' (RNA-seq)').str.replace('-', '.', regex=False)
        source = folder/'GSE219011_RSEM_Gene_count_VST_wGeneSymbols.txt.gz'
        table = pd.read_csv(source, sep='\t')
        assert set(table.columns[3:]) == set(columns) and columns.is_unique
        data = symbols(table[['OfficialSymbol', *columns]], 'OfficialSymbol')
        data.columns = meta.index
        meta['data_file'] = source.name
        meta['normalization'] = 'Submitter DESeq2 VST; duplicate official symbols median'
    else:
        assert len(meta) == 9 and meta.title.str.fullmatch(r'D\d+ PB Sample \d+').all()
        meta['subject'] = meta.title.str.extract(r'Sample (\d+)$')[0]
        meta['stage'] = meta['differentiation stage'].str.split().str[0].map(day)
        assert meta['stage'].equals(meta.title.str.split().str[0].map(day))
        assert not meta.duplicated(['subject', 'stage']).any()
        columns = []
        for gsm, row in meta.iterrows():
            name = row.supplementary_file_1.rsplit('/', 1)[-1]
            if (folder/name).is_file():
                payload = gzip.decompress((folder/name).read_bytes())
            else:
                with tarfile.open(folder/'GSE194123_RAW.tar') as archive:
                    matches = [m for m in archive if m.isfile() and Path(m.name).name == name]
                    assert len(matches) == 1, (gsm, name)
                    payload = gzip.decompress(archive.extractfile(matches[0]).read())
            encoding = 'utf-16' if payload.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
            frame = pd.read_csv(io.BytesIO(payload), sep='\t', encoding=encoding)
            assert {'GeneName', 'GeneId', 'GeneBiotype', row.title} <= set(frame), gsm
            assert frame.GeneBiotype.eq('protein_coding').any(), gsm
            values = frame[row.title]
            assert (values.dropna() >= 0).all()
            tidy = pd.DataFrame({'gene_symbol': frame.GeneName, gsm: np.log1p(values)})
            columns.append(symbols(tidy, 'gene_symbol'))
        data = pd.concat(columns, axis=1, join='inner').dropna()
        meta['data_file'] = meta.supplementary_file_1.str.rsplit('/', n=1).str[-1]
        meta['normalization'] = 'log1p of submitter RPKM; duplicate symbols median; intersection of samples'
    assert meta.index.is_unique and set(meta.index) == set(data.columns)
    assert np.isfinite(data.to_numpy()).all()
    meta.to_csv(root/f'data/metadata_{accession}.tsv', sep='\t')
    data.to_csv(root/f'data/expression_{accession}.tsv', sep='\t')
    data.to_parquet(root/f'data/expression_{accession}.parquet')
    print(accession, data.shape, meta.groupby('stage').size().to_dict(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('accession', choices=['GSE219011', 'GSE194123'])
    args = parser.parse_args()
    normalize(args.root, args.accession)
