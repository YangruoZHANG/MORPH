"""Audit and export the frozen Xenium breast inputs without running MORPH."""
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, spearmanr

GROUPS = {
    'R0-b0': ('R0', 'Stromal', 2599),
    'R1-b0': ('R1', 'B_cell', 439),
    'R1-b1': ('R1', 'CD8_T', None),
    'R1-b2': ('R1', 'Macrophage', None),
    'R2-b0': ('R2', 'Malignant_epithelial', 8298),
    'R2-b1': ('R2', 'Stromal', None),
}
REFERENCES = {
    'GSE219011': ('GSE219011_RSEM_Gene_count_VST_wGeneSymbols.txt.gz', 22, '3', '0, 30 min, 2h30, 6h, 12h, 1, 3, 6, 10, 13 days', 'temporal'),
    'GSE194123': ('GSE194123_RAW.tar', 9, '3 experiments', 'D0, D4, D10', 'temporal'),
    'GSE176078': ('GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz', 26, '26 primary tumors', 'author cell annotations required', 'cell_state'),
    'GSE110021': ('GSE110021_counts.voom.annot.txt.gz', 12, 'WI-38 cell line', 'D1 and D20 +/- TGFb in triplicate', 'activation_contrast'),
    'GSE3893': ('GSE3893_family.soft.gz', 24, '9 matched tumors', 'DCIS/IDC; GPL96 and GPL570 include repeated tumors', 'pathology_paired'),
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def paths(repo):
    root = repo / 'SUBMISSION_FINAL'
    snapshot = root / 'outputs/NicheForest_state_forests_v70_FROZEN_20261025'
    frozen = snapshot / 'outputs'
    base = frozen / 'Count_spatial_agreement_states_v70_20261025/ensemble'
    original = frozen / 'NicheForest_current_research_freeze_20261024/data'
    fig = root / 'outputs/Figures_124_unified_trajectories_20261025/figure4/source_data'
    return {
        'whole': original / 'BREAST_ORIGINAL_COUNTS.h5ad',
        'cells': original / 'PUBLISHED_CELL_METADATA.csv',
        'roots': original / 'CANONICAL_SPATIAL_ANCHORS.csv',
        'units': base / 'EXACT_STATE_UNITS.csv',
        'members': base / 'EVERY_OBSERVED_CELL_STATE_MEMBERSHIP.csv',
        'nuclear': frozen / 'Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz',
        'operator': base / 'MEAN_STATE_OPERATOR.npz',
        'core': frozen / 'Marker_disjoint_lineage_state_forests_v59_20261025/EXACT_CORE_CELL_INPUT.csv',
        'cohorts': fig / 'FROZEN_COHORT_STEP_ASSIGNMENTS.csv',
        'catalog': fig / 'ORIGINAL_43_PROGRAM_CATALOG.csv',
        'fig6_program_scores': fig / 'ALL_UNIT_43_PROGRAM_SCORES.csv',
        'enrichment': fig / 'ALL_COMPETITIVE_SPATIAL_BLOCK_GENE_SET_TESTS.csv',
        'go_catalog': fig / 'GO_Biological_Process_2023.gmt',
        'reactome_catalog': fig / 'Reactome_2022.gmt',
        'holdout': base / 'complete_catalog/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv',
        'fig3_script': root / 'algorithm/visualization/revise_fig1_heatmap_boxplot_20261029.py',
        'fig6_script': root / 'algorithm/visualization/restore_figure4_enrichment_v70_20261025.py',
        'marker_script': root / 'algorithm/visualization/render_checked_state_suite_20261025.py',
        'snapshot_manifest': snapshot / 'SHA256_MANIFEST.json',
        'unidentified_gse': root / 'data/raw_cell_dense_embedding_bundle/GSE/raw_cells.h5ad',
        **{cohort: base / 'WholeCell' / f'{r}_{i}' / 'FULL_STATE_NODES.csv'
           for cohort, (r, i, _) in GROUPS.items()},
        **{f'fig3_{r}': root / f'tmp/breast_review_20261029/assets/{r}_observed_evidence.csv'
           for r in ['R0', 'R1', 'R2']},
    }


def inventory(repo, out, digest):
    files = subprocess.run(['rg', '--files', '--hidden', '-g', '!**/.git/**',
                            '-g', '!**/.pytest_cache/**'], cwd=repo,
                           capture_output=True, encoding='utf-8')
    (out / 'inventory_search_stderr.txt').write_text(files.stderr, encoding='utf-8')
    pending = out / '00_file_inventory.partial.tsv'
    with pending.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['relative_path', 'suffix', 'size_bytes', 'mtime', 'kind_guess', 'content_hash'])
        for name in files.stdout.splitlines():
            path = repo / name
            try:
                stat = path.stat()
            except OSError:
                continue
            suffix = path.suffix.lower()
            writer.writerow([path.relative_to(repo).as_posix(), suffix, stat.st_size,
                             datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                             suffix.lstrip('.') or 'other', digest.get(path, '')])
    pending.replace(out / '00_file_inventory.tsv')


def npz_shape(path):
    with ZipFile(path) as archive, archive.open('shape.npy') as stream:
        return tuple(np.load(stream, allow_pickle=False))


def literal(path, variable):
    for node in ast.parse(path.read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == variable for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f'{variable} missing from {path}')


def audit(repo, out, p):
    hashes = {path: sha(path) for path in p.values() if path.is_file()}
    audit_file = out / '01_INPUT_AUDIT.md'
    audit_file.write_text('# Frozen v70 input audit\n\n' + '\n'.join(
        f'- {"FOUND" if path.is_file() else "MISSING_INPUT"} `{path.relative_to(repo).as_posix()}`'
        + (f' SHA-256 `{hashes[path]}`' if path in hashes else '')
        for path in p.values()), encoding='utf-8')
    raw = ad.read_h5ad(p['whole'], backed='r')
    try:
        shape, genes, names = raw.shape, raw.var_names.tolist(), raw.obs_names.tolist()
    finally:
        raw.file.close()
    cells = pd.read_csv(p['cells'], dtype={'cell_name': str})
    members = pd.read_csv(p['members'], dtype={'cell_name': str})
    core = pd.read_csv(p['core'], dtype={'cell_name': str})
    units = pd.read_csv(p['units'])
    cohorts = pd.read_csv(p['cohorts'])
    roots = pd.read_csv(p['roots'])
    assert shape == (167780, 313) and len(set(genes)) == 313
    assert cells.cell_name.tolist() == names
    assert len(members) == len(core) == 99224 and members.raw_row.is_unique
    assert np.array_equal(cells.cell_name.iloc[members.raw_row], members.cell_name)
    assert np.array_equal(core.raw_row.iloc[members.core_cell_id], members.raw_row)
    assert len(units) == 16985 and len(set(members.unit_node_id)) == 16985
    assert npz_shape(p['nuclear']) == shape and npz_shape(p['operator']) == (16985, 99224)
    assert dict(zip(roots.root_id, roots.root_cluster)) == {'R0': 'C13', 'R1': 'C00', 'R2': 'C21'}
    assert set(cohorts.cohort) == set(GROUPS) and cohorts.node_id.nunique() == 13239
    assert not cohorts.duplicated(['cohort', 'node_id']).any()
    observed = []
    for key, (root, identity, expected) in GROUPS.items():
        rows = cohorts.loc[cohorts.cohort.eq(key)].set_index('node_id').sort_index()
        forest = pd.read_csv(p[key]).set_index('node_id').sort_index()
        assert rows.index.equals(forest.index)
        assert np.allclose(rows.pseudotime, forest.pseudotime, rtol=0, atol=1e-12)
        ranks = (rankdata(rows.pseudotime) - 1) / (len(rows)-1)
        assert np.allclose(ranks, rows.tau_rank) and (np.minimum((ranks*4).astype(int), 3) == rows.step).all()
        assert expected is None or len(rows) == expected
        observed.append(f'| {key} | {root} | {identity} | {len(rows)} |')
    markers = literal(p['marker_script'], 'MARKERS')
    markers['Lipid'] = literal(p['fig3_script'], 'CASES')[2][2][-4:]
    catalog = pd.read_csv(p['catalog'])
    assert len(catalog) == 43
    enrich = pd.read_csv(p['enrichment'])
    displayed = {r: pd.read_csv(p[f'fig3_{r}']).groupby('quartile').display_program.median().round(3).tolist()
                 for r in ['R0', 'R1', 'R2']}
    assert displayed == {'R0': [-.116,.115,.296,.344], 'R1': [-.850,-.800,-.614,.213],
                         'R2': [-.262,.085,.169,.215]}
    note = '\n'.join(f'| {k} | {", ".join(g)} |' for k, g in markers.items())
    with audit_file.open('a', encoding='utf-8') as stream:
        stream.write(f"""

## PASS — aligned inputs

The frozen Fig. 6 loader traces to the v70 snapshot above via
`render_checked_state_suite_20261025.py:92–100`. The published Fig. 3
marker lists are literal source definitions, and the Fig. 6 assignments
are the exported `FROZEN_COHORT_STEP_ASSIGNMENTS.csv`.

- Whole-cell H5AD: {shape[0]:,} cells × {shape[1]} genes, original cell IDs
  in obs and gene roster in var. Nuclear Q20 sparse counts have the same shape.
- Published metadata: `cell_name, raw_row, fixed_graph_partition, identity`,
  {cells.fixed_graph_partition.nunique()} display partitions.
- Membership: `core_cell_id, raw_row, cell_name, unit_node_id`, {len(members):,}
  marker-supported cells in {len(units):,} states. Join order verified against source cell IDs.
- State assignment: `node_id, root_id, identity, pseudotime, tau_rank, step, n_raw_cells`.
  Pseudotime checked against all six frozen WholeCell forests. Within-cohort rank and step verified.
- Anchors: R0:C13, R1:C00, R2:C21. Six cohorts cover {cohorts.node_id.nunique():,} unique states.
- Fig. 6: {len(catalog)} programmes, {len(enrich):,} competitive tests,
  {int(enrich.significant.sum()):,} positive calls in the frozen source table.
- Fig. 3 displayed programme medians across S0–S3: {displayed}. These are
  display scores. Validation effects below use the Fig. 6 cell-normalized expression.
- Existing held-gene tests are catalogued separately. Per-target external
  validation on excluded-gene forests has not been run.
- No clonal branch ID in the frozen cohort table. Cohort names such as R1-b0
  are figure identifiers and are not branch labels.
- Sample identifier xe1 follows the published breast data filenames. No donor replicates assigned.
- `GSE` is a local alias. Its accession and subject overlap remain UNVERIFIED.
  Its curated raw-cell H5AD has shape 187,215 × 500 and contains
  perturbation and MERFISH fields but an empty `uns` and no patient ID.
  Also inspected `data/标签/trajectory_marker_table_annotation_v3/GSE/GSE_expression_source_v3.csv`
  and the GSE truth-first annotation manifest. Neither establishes sample overlap.

| Cohort | Root | Identity | States |
|---|---|---|---:|
{chr(10).join(observed)}

| Frozen display panel | Genes |
|---|---|
{note}
""")
    return genes, cohorts, markers, catalog


def export(out, p, genes, cohorts, markers, catalog):
    dest = out / 'data'
    dest.mkdir(exist_ok=True)
    core_rows = pd.read_csv(p['core']).raw_row.to_numpy()
    mean = sparse.load_npz(p['operator']).tocsr()
    assert np.allclose(np.asarray(mean.sum(axis=1)).ravel(), 1)
    memberships = pd.read_csv(p['members']).sort_values('core_cell_id')
    assert np.array_equal(mean.tocsc().indices, memberships.unit_node_id.to_numpy())
    raw = ad.read_h5ad(p['whole'])
    matrices = {'Nuclear': sparse.load_npz(p['nuclear']), 'WholeCell': raw.X}
    state_frames, trend_frames, effect_frames = [], [], []
    for view, matrix in matrices.items():
        counts = sparse.csr_matrix(matrix, dtype=np.float64)
        assert np.isfinite(counts.data).all() and (counts.data >= 0).all()
        depth = np.asarray(counts.sum(axis=1)).ravel()
        scaled = counts[core_rows].multiply(
            (np.median(depth[depth > 0]) / np.maximum(depth[core_rows], 1))[:, None]
        ).tocsr()
        scaled.data = np.log1p(scaled.data)
        expression = (mean @ scaled).toarray()
        np.savez_compressed(dest / f'state_expression_{view}.npz', expression=expression, genes=np.asarray(genes))
        for key, rows in cohorts.groupby('cohort', sort=False):
            x = expression[rows.node_id]
            stage = rows.step.to_numpy()
            meta = rows[['root_id', 'cohort', 'identity', 'node_id', 'pseudotime', 'tau_rank', 'step',
                         'n_raw_cells', 'published_cell_type', 'stage']].rename(
                columns={'node_id': 'state_id', 'pseudotime': 'tau0_raw', 'tau_rank': 'tau0_rank01', 'step': 'quartile', 'n_raw_cells': 'n_cells'}
            )
            meta = meta.assign(dataset='xenium_breast', count_view=view, sample_id='xe1', branch_id=pd.NA)
            meta['quartile'] = 'S' + meta.quartile.astype(str)
            state_frames.append(meta)
            for s in range(4):
                subset = x[stage == s]
                trend_frames.append(pd.DataFrame(dict(
                    dataset='xenium_breast', cohort=key, root_id=rows.root_id.iloc[0], count_view=view,
                    stage=f'S{s}', gene_symbol=genes, n_states=len(subset),
                    expression_mean=subset.mean(0), expression_median=np.median(subset, axis=0),
                    expression_scale='state mean of cell log1p median-depth normalized counts',
                )))
            result = []
            for col in range(len(genes)):
                y = x[:, col]
                result.append(spearmanr(rows.tau_rank, y).statistic if np.ptp(y) else np.nan)
            effect_frames.append(pd.DataFrame(dict(
                cohort=key, root_id=rows.root_id.iloc[0], count_view=view, gene_symbol=genes,
                effect_late_minus_early=x[stage == 3].mean(0)-x[stage == 0].mean(0),
                spearman_gene_vs_pseudotime=result, n_states=len(rows), gene_detected_fraction=(x > 0).mean(0),
                gene_disjoint_refit_available='UNVERIFIED_FOR_GENE_LEVEL_CONTRAST',
            )))
    pd.concat(state_frames).to_parquet(dest / 'target_states.parquet', index=False)
    pd.concat(trend_frames).to_csv(dest / 'target_gene_trends.csv', index=False)
    pd.concat(effect_frames).to_csv(dest / 'target_gene_effects.csv', index=False)
    records = []
    for key, panels in {'R0-b0': ['ECM'], 'R2-b1': ['ECM'], 'R1-b0': ['Secretory'],
                        'R2-b0': ['Lipid', 'Luminal', 'Basal', 'Cycling', 'Junction']}.items():
        for panel in panels:
            records.extend((key, panel, g, g in genes, 'frozen display marker') for g in markers[panel])
    for panel in catalog.itertuples():
        records.extend((key, panel.program, g, g in genes, 'frozen Fig. 6 measured catalogue')
                       for key in GROUPS for g in panel.measured_genes.split(';'))
    pd.DataFrame(records, columns=['cohort', 'program_name', 'gene_symbol', 'member_flag', 'original_use']).to_csv(
        dest / 'target_programmes.csv', index=False
    )
    print('PASS: exported fixed state, gene and programme inputs')


def references(out, download, primary):
    checks = []
    folder = out / 'data/external_references'
    if download:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / '.gitignore').write_text('*\n!.gitignore\n', encoding='utf-8')
    for accession, (name, gsm_count, subjects, stages, kind) in REFERENCES.items():
        if primary and kind != 'temporal':
            continue
        base = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:-3]}nnn/{accession}'
        category = 'soft' if name.endswith('.soft.gz') else 'suppl'
        urls = [f'{base}/soft/{accession}_family.soft.gz', f'{base}/{category}/{name}']
        if accession == 'GSE3893':
            urls = []
            for platform in ['GPL96', 'GPL570']:
                urls.extend([f'{base}/matrix/{accession}-{platform}_series_matrix.txt.gz',
                             f'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/{platform}/annot/{platform}.annot.gz'])
        for url in dict.fromkeys(urls):
            path = folder / url.rsplit('/', 1)[-1]
            opts = ['--output', str(path.with_suffix(path.suffix + '.partial'))] if download else ['--head']
            cached = download and path.is_file() and path.stat().st_size
            result = (subprocess.CompletedProcess([], 0, stdout='Reused local download', stderr='') if cached else
                      subprocess.run(['curl', '-fLsS', '--connect-timeout', '8', '--max-time',
                                      '120' if download else '15', '--speed-time', '20', '--speed-limit', '512',
                                      *opts, url], capture_output=True, text=True))
            if download and not cached and not result.returncode:
                path.with_suffix(path.suffix + '.partial').replace(path)
            checks.append(dict(reference_id=accession, reference_type=kind,
                official_series=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}',
                geo_reported_gsm_count=gsm_count, geo_reported_subjects=subjects, geo_reported_stages=stages,
                url=url, checked_at=datetime.now(timezone.utc).isoformat(),
                status=('DOWNLOAD_BLOCKED' if download else 'HEAD_FAILED') if result.returncode else (
                    'DOWNLOADED_UNVALIDATED' if download else 'HEAD_OK'),
                exit_code=result.returncode, response=(result.stderr or result.stdout).strip(),
                path=str(path) if path.is_file() else '', sha256=sha(path) if path.is_file() else '',
                size_bytes=path.stat().st_size if path.is_file() else None,
                sample_overlap='UNVERIFIED', usage='Public GEO processed data; accession-specific terms not independently verified'))
            print(accession, checks[-1]['status'], checks[-1]['response'][:200], flush=True)
    pd.DataFrame(checks).to_csv(out / ('02_REFERENCE_PROVENANCE.tsv' if download else 'reference_head_checks.tsv'), sep='\t', index=False)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--output-root', type=Path, help='Write an isolated audit or replay')
    parser.add_argument('--skip-inventory', action='store_true', help='Reuse an existing repository inventory')
    parser.add_argument('--download-refs', action='store_true')
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--primary-only', action='store_true')
    scope.add_argument('--all', action='store_true')
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    out = args.output_root or repo / 'outputs/biological_reference_validation_20261121'
    out.mkdir(parents=True, exist_ok=True)
    p = paths(repo)
    inputs = audit(repo, out, p)
    print('PASS: checked frozen v70 shape, cell IDs, membership, cohort ranks and anchors', flush=True)
    if args.check_only:
        references(out, False, False)
        inventory_path = out / '00_file_inventory.tsv'
        if not args.skip_inventory and (not inventory_path.exists() or not inventory_path.stat().st_size):
            inventory(repo, out, {path: sha(path) for path in p.values() if path.is_file()})
        return 0
    export(out, p, *inputs)
    if args.download_refs:
        references(out, True, args.primary_only)
        return analyse(out, args.primary_only, args.seed)
    return 0


def analyse(out, primary_only, seed):
    scripts = Path(__file__).resolve().parent
    error = False
    for accession in ['GSE219011', 'GSE194123']:
        normalize = [str(scripts/'normalize_temporal.py'), str(out), accession]
        score = [str(scripts/'score_bulk.py'), '--expression', str(out/f'data/expression_{accession}.tsv'),
                 '--metadata', str(out/f'data/metadata_{accession}.tsv'), '--output-root', str(out),
                 '--reference-id', accession, '--seed', str(seed)]
        for command in [normalize, score]:
            if subprocess.run([sys.executable, *command]).returncode:
                error = True
                break
    if not primary_only:
        for script in ['score_ecm.py', 'score_pathology.py']:
            error |= bool(subprocess.run([sys.executable, str(scripts/script), str(out), '--seed', str(seed)]).returncode)
        # Full cohort atlas scoring requires a verified author cell annotation table and matrix.
        print('GSE176078: NOT_RUN unless separately validated and scored', file=sys.stderr)
        error = True
    error |= bool(subprocess.run([sys.executable, str(scripts/'make_figures.py'), str(out)]).returncode)
    return 2 if error else 0


if __name__ == '__main__':
    sys.exit(main())
