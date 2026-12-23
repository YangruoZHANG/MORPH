"""Audit the frozen temporal outputs and replay the existing scoring pipeline."""
import argparse
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from run_all import analyse, audit, export, paths, sha
from score_bulk import correlation

MARKERS = ('DERL3','MZB1','PRDM1','SLAMF7','TENT5C','TNFRSF17')
SEED = 20261122
PROPOSALS = 2000
KEEP = 200


def replay(repo, root, out):
    replay_root = out/'cached_replay'
    cache = replay_root/'data/external_references'
    cache.mkdir(parents=True, exist_ok=True)
    provenance = pd.read_csv(root/'02_REFERENCE_PROVENANCE.tsv', sep='\t').dropna(subset=['path','sha256'])
    for row in provenance.itertuples():
        if row.reference_id == 'GSE176078':
            continue
        source = root/row.path
        if not source.is_file():
            continue
        assert sha(source) == row.sha256, row.path
        dest = cache/source.name
        if not dest.exists():
            shutil.copyfile(source,dest)
        assert sha(dest) == row.sha256, str(dest)
    p = paths(repo)
    export(replay_root,p,*audit(repo,replay_root,p))
    analyse(replay_root,False,20261121)
    records = []
    for original in sorted((root/'metrics').glob('GSE*/*.csv')):
        name = original.relative_to(root)
        reproduced = replay_root/name
        before, after = sha(original), sha(reproduced)
        records.append((name.as_posix(),before,after,before == after))
    comparison = pd.DataFrame(records,columns=['path','original_sha256','replay_sha256','byte_identical'])
    comparison.to_csv(out/'replay_comparison.tsv',sep='\t',index=False)
    assert comparison.byte_identical.all(),comparison.loc[~comparison.byte_identical]


def signs(effect, ref):
    valid = np.isfinite(effect) & np.isfinite(ref) & (effect != 0) & (ref != 0)
    k, n = int((np.sign(effect[valid]) == np.sign(ref[valid])).sum()), int(valid.sum())
    return k,n,100*k/n if n else np.nan,correlation(effect[valid],ref[valid])


def pseudo_sets(rng, features, profiles, marker_indices, eligible, effect, ref):
    """Select control sets by fixed nuisance distances before scoring signs."""
    pair = np.triu_indices(len(marker_indices),1)
    targets = features[marker_indices]
    distances = np.linalg.norm(features[eligible,None,:]-targets[None,:,:],axis=2)
    pools = [eligible[np.argsort(distances[:, i],kind='stable')[:30]] for i in range(len(marker_indices))]
    target_corr = np.sort(np.abs(np.corrcoef(profiles[:,marker_indices],rowvar=False)[pair]))
    proposals = {}
    for _ in range(PROPOSALS):
        picked = []
        for pool in pools:
            choices = [i for i in pool if i not in picked]
            picked.append(int(rng.choice(choices)))
        if tuple(picked) in proposals:
            continue
        corr = np.sort(np.abs(np.corrcoef(profiles[:,picked],rowvar=False)[pair]))
        feat_loss = float(np.mean(np.abs(features[picked]-targets)))
        corr_loss = float(np.mean(np.abs(corr-target_corr)))
        proposals[tuple(picked)] = feat_loss,corr_loss
    ordered = sorted(proposals, key=lambda x:(sum(proposals[x]),x))
    rows = []
    for rank, picked in enumerate(ordered[:KEEP],1):
        ids = list(picked)
        k,n,pct,rho = signs(effect[ids],ref[ids])
        rows.append((rank,ids,*proposals[picked],k,n,pct,rho))
    return rows, len(proposals)


def diagnostics(root,out):
    rng = np.random.default_rng(SEED)
    panel = pd.read_csv(root/'data/target_gene_effects.csv').query("cohort == 'R1-b0' and count_view == 'Nuclear'").set_index('gene_symbol').sort_index()
    trends = pd.read_csv(root/'data/target_gene_trends.csv').query("cohort == 'R1-b0' and count_view == 'Nuclear'")
    stage = trends.pivot(index='stage',columns='gene_symbol',values='expression_mean').reindex(columns=panel.index)
    sd = stage.std(ddof=0).replace(0,np.nan)
    effect = panel.effect_late_minus_early.div(sd).to_numpy()
    marker_rows, groups, null, reasons, matched, intervals = [], [], [], [], [], []
    for accession in ['GSE219011','GSE194123']:
        raw_expr = pd.read_csv(root/f'data/expression_{accession}.tsv',sep='\t',index_col=0)
        expr = raw_expr.reindex(panel.index)
        meta = pd.read_csv(root/f'data/metadata_{accession}.tsv',sep='\t',index_col=0).loc[expr.columns]
        course = expr.T.groupby([meta.subject,meta.stage]).mean()
        left,right = course.xs(meta.stage.min(),level='stage'),course.xs(meta.stage.max(),level='stage')
        subjects = left.index.intersection(right.index)
        diffs = (right.loc[subjects]-left.loc[subjects]).div(course.std(ddof=0).replace(0,np.nan),axis=1)
        values = diffs.to_numpy()
        ref = values.mean(axis=0)
        old = pd.read_csv(root/f'metrics/{accession}/temporal_concordance_summary.csv').set_index('target_programme')
        valid = np.isfinite(effect) & np.isfinite(ref) & (effect != 0) & (ref != 0)
        for i,g in enumerate(panel.index):
            if g not in raw_expr.index:
                reason = 'absent_reference_symbol'
            elif not np.isfinite(effect[i]):
                reason = 'MORPH_sd_zero_or_undefined'
            elif effect[i] == 0:
                reason = 'MORPH_zero_endpoint_effect'
            elif not np.isfinite(ref[i]):
                reason = 'reference_constant_profile_or_nonfinite'
            elif ref[i] == 0:
                reason = 'reference_zero_mean_paired_endpoint_effect'
            else:
                reason = 'evaluable'
            assert (reason=='evaluable') == valid[i]
            reasons.append((accession,g,reason,float(effect[i]),float(ref[i])))
            if g in MARKERS:
                for j,subject in enumerate(subjects):
                    v=values[j,i]
                    marker_rows.append((accession,subject,g,float(v),np.sign(v),float(effect[i]),np.sign(effect[i]),reason))
        for programme, idx in [('Secretory',panel.index.isin(MARKERS)),('all_measured_intersection',np.ones(len(panel),bool))]:
            r = old.loc[programme]
            fixed = idx & valid
            k,n,pct,rho = signs(effect[idx],ref[idx])
            assert (k,n)==(r.n_concordant,r.n_evaluable) and np.isclose(rho,r.effect_spearman_rho)
            intervals.append((accession,programme,r.direction_ci_low,r.direction_ci_high,
                              r.effect_spearman_ci_low,r.effect_spearman_ci_high,len(subjects),
                              'paired-subject resampling descriptive interval'))
            for j,subject in enumerate(subjects):
                reduced = np.delete(values,j,axis=0).mean(axis=0)
                for kind, v in [('single_pair',values[j]),('leave_one_pair_out',reduced)]:
                    stats = signs(effect[fixed],v[fixed])
                    groups.append((accession,programme,kind,subject,int(fixed.sum()),*stats))
            for flips in itertools.product([-1,1],repeat=len(subjects)):
                v=(values[:,fixed]*np.array(flips)[:,None]).mean(axis=0)
                # Keep observed denominator fixed exactly as the legacy scorer.
                s=int((np.sign(effect[fixed])==np.sign(v)).sum())
                null.append((accession,programme,';'.join(map(str,subjects)),';'.join(map(str,flips)),
                             s,n,100*s/n,correlation(effect[fixed],v)))
        # Match on detection/mean expression marginal ranks in both datasets
        # and on the distribution of absolute within-set reference correlations.
        rank = pd.DataFrame({'morph_detect':panel.gene_detected_fraction,'morph_mean':stage.mean(),
                             'ref_detect':(expr>0).mean(axis=1).where(expr.notna().any(axis=1)),
                             'ref_mean':course.mean()}).rank(pct=True).to_numpy()
        indices = np.flatnonzero(valid & panel.index.isin(MARKERS))
        candidates = np.flatnonzero(valid & ~panel.index.isin(MARKERS))
        rows,n_proposals = pseudo_sets(rng,rank,course.to_numpy(),indices,candidates,effect,ref)
        for rank, ids, loss, corr, k,n,pct,rho in rows:
            matched.append((accession,rank,n_proposals,';'.join(panel.index[ids]),loss,corr,k,n,pct,rho))
    specifications = {
        'marker_paired_effects.csv':(marker_rows,'reference_id,subject,gene,reference_effect,reference_sign,morph_effect,morph_sign,pooled_eligibility'),
        'subject_and_lodo.csv':(groups,'reference_id,programme,analysis,subject,fixed_pooled_n,k,n,percent,spearman'),
        'paired_sign_flip_distribution.csv':(null,'reference_id,programme,subject_order,sign_pattern,k,n,percent,spearman'),
        'exclusion_by_gene.csv':(reasons,'reference_id,gene,reason,morph_effect,reference_effect'),
        'marker_matched_pseudo_sets.csv':(matched,'reference_id,nuisance_match_rank,unique_proposals,genes,feature_loss,absolute_correlation_loss,k,n,percent,spearman'),
        'descriptive_intervals.csv':(intervals,'reference_id,programme,direction_resampling_low,direction_resampling_high,spearman_resampling_low,spearman_resampling_high,n_endpoint_pairs,interpretation'),
    }
    for filename,(rows,columns) in specifications.items():
        pd.DataFrame(rows,columns=columns.split(',')).to_csv(out/filename,index=False)
    reason_table = pd.DataFrame(reasons,columns=['reference_id','gene','reason','morph_effect','reference_effect'])
    reason_table.groupby(['reference_id','reason']).size().rename('n').to_csv(out/'exclusion_counts.csv')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo',type=Path)
    cli.add_argument('--replay',action='store_true')
    args=cli.parse_args()
    root=args.repo/'outputs/biological_reference_validation_20261121'
    out=root/'followup'
    out.mkdir(exist_ok=True)
    diagnostics(root,out)
    if args.replay:
        replay(args.repo.resolve(),root.resolve(),out.resolve())
    (out/'runtime.json').write_text(json.dumps({'python':sys.version,'dependencies':{
        n:version(n) for n in ('anndata','numpy','pandas','pyarrow','scipy','matplotlib')},
        'exploratory_seed':SEED,'proposals_per_reference':PROPOSALS,'kept_sets':KEEP},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
