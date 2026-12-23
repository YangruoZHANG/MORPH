"""Paired temporal and condition contrasts on verified sample-by-gene inputs."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


def correlation(x, y):
    return spearmanr(x, y).statistic if len(x) >= 3 and np.ptp(x) and np.ptp(y) else np.nan


def interval(draws):
    finite = np.asarray(draws)[np.isfinite(draws)]
    return np.quantile(finite, [.025, .975]) if len(finite) else [np.nan, np.nan]


def score(expression, samples, target, programme, seed):
    """Use only metadata-identified subjects with both actual endpoints."""
    assert samples.index.is_unique and expression.index.is_unique and expression.columns.is_unique
    assert set(samples.index) == set(expression.columns)
    assert np.isfinite(expression.to_numpy()).all()
    samples = samples.loc[expression.columns]
    trajectory = expression.T.groupby([samples.subject, samples.stage]).mean()
    stages = sorted(samples.stage.unique())
    early, late = stages[0], stages[-1]
    left, right = trajectory.xs(early, level='stage'), trajectory.xs(late, level='stage')
    subjects = left.index.intersection(right.index)
    sd = trajectory.std(ddof=0).replace(0, np.nan)
    delta = (right.loc[subjects] - left.loc[subjects]).div(sd, axis=1)
    shared = [g for g in programme if g in expression.index and g in target.index]
    morph = target.reindex(shared).to_numpy(float)
    values = delta[shared].to_numpy()
    ref = values.mean(axis=0) if len(subjects) and shared else np.full(len(shared), np.nan)
    valid = np.isfinite(morph) & np.isfinite(ref) & (morph != 0) & (ref != 0)
    k = int(np.sum(np.sign(morph[valid]) == np.sign(ref[valid])))
    n = int(valid.sum())
    by_gene = pd.DataFrame({'gene_symbol': shared, 'morph_effect': morph, 'reference_effect': ref,
                            'evaluable': valid, 'concordant': valid & (np.sign(morph) == np.sign(ref))})
    rng = np.random.default_rng(seed)
    rho_draws, concordance_draws, null_scores, lodo = [], [], [], []
    for i in range(len(subjects)):
        keep = np.arange(len(subjects)) != i
        if keep.any():
            lodo.append(correlation(morph[valid], values[keep][:, valid].mean(axis=0)))
    for _ in range(2000 if len(subjects) >= 2 and n else 0):
        boot = values[rng.integers(0, len(subjects), len(subjects))][:, valid].mean(axis=0)
        rho_draws.append(correlation(morph[valid], boot))
        concordance_draws.append(100 * np.mean(np.sign(morph[valid]) == np.sign(boot)))
    for flips in itertools.product([-1, 1], repeat=len(subjects)) if 0 < len(subjects) <= 12 and n else []:
        flip = (values[:, valid] * np.asarray(flips)[:, None]).mean(axis=0)
        null_scores.append(100 * np.mean(np.sign(morph[valid]) == np.sign(flip)))
    rho_lo, rho_hi = interval(rho_draws)
    sign_lo, sign_hi = interval(concordance_draws)
    finite_lodo = [v for v in lodo if np.isfinite(v)]
    stage_scores = trajectory[shared].sub(trajectory[shared].mean()).div(sd[shared]).mean(axis=1)
    trajectory_plot = stage_scores.groupby(level='stage').agg(['mean', 'count'])
    summary = dict(n_measured_genes=len(programme), n_shared_genes=len(shared),
                   n_informative_genes=n, n_evaluable=n, n_concordant=k,
                   direction_concordance_percent=100*k/n if n else np.nan,
                   direction_ci_low=sign_lo, direction_ci_high=sign_hi,
                   effect_spearman_rho=correlation(morph[valid], ref[valid]),
                   effect_spearman_ci_low=rho_lo, effect_spearman_ci_high=rho_hi,
                   effect_kendall_tau=kendalltau(morph[valid], ref[valid]).statistic if n >= 3 else np.nan,
                   reference_programme_trend_rho=correlation(trajectory_plot.index.to_numpy(), trajectory_plot['mean'].to_numpy()),
                   n_donors=samples.subject.nunique(), n_endpoint_donors=len(subjects),
                   endpoint_subjects=';'.join(map(str, subjects)), n_true_timepoints=len(stages),
                   leave_one_donor_out_range=f'{min(finite_lodo):.6g} to {max(finite_lodo):.6g}' if finite_lodo else '',
                   negative_control_score=float(np.mean(null_scores)) if null_scores else np.nan,
                   reversed_morph_concordance_percent=100*(n-k)/n if n else np.nan,
                   status='DESCRIPTIVE_INSUFFICIENT_EVIDENCE' if n < 10 or len(subjects) < 2 else 'EVALUATED',
                   limitation='Independent-subject overlap UNVERIFIED. Endpoint CI resamples paired subjects; no tissue-level replication.')
    assert not n or np.isclose(summary['direction_concordance_percent'], 100 * by_gene.concordant.sum()/n)
    return summary, by_gene, trajectory_plot.reset_index(), delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expression', required=True, type=Path, help='Verified gene×GSM TSV, on documented transformed scale')
    parser.add_argument('--metadata', required=True, type=Path, help='Verified TSV indexed by GSM, with subject and numeric stage')
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--reference-id', required=True)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    expr = pd.read_csv(args.expression, sep='\t', index_col=0)
    meta = pd.read_csv(args.metadata, sep='\t', index_col=0)
    root = args.output_root
    effects = pd.read_csv(root/'data/target_gene_effects.csv')
    morph = effects.loc[effects.cohort.eq('R1-b0') & effects.count_view.eq('Nuclear')].set_index('gene_symbol')
    trends = pd.read_csv(root/'data/target_gene_trends.csv')
    target_trends = trends.loc[trends.cohort.eq('R1-b0') & trends.count_view.eq('Nuclear')]
    spread = target_trends.pivot(index='stage', columns='gene_symbol', values='expression_mean').std(ddof=0)
    target = morph.effect_late_minus_early.div(spread.replace(0, np.nan))
    panels = pd.read_csv(root/'data/target_programmes.csv')
    panel = panels.loc[panels.cohort.eq('R1-b0') & panels.program_name.eq('Secretory'), 'gene_symbol'].tolist()
    out = root/'metrics'/args.reference_id
    out.mkdir(parents=True, exist_ok=True)
    rows, genes = [], []
    for label, selected in [('Secretory', panel), ('all_measured_intersection', target.index.tolist())]:
        summary, detail, trajectory, delta = score(expr, meta, target, selected, args.seed)
        rows.append(dict(reference_id=args.reference_id, reference_type='temporal', cohort='R1-b0',
                         count_view='Nuclear', target_programme=label, **summary))
        genes.append(detail.assign(target_programme=label, reference_id=args.reference_id))
        if label == 'Secretory':
            trajectory.to_csv(out/'programme_by_day.csv', index=False)
            delta.to_csv(out/'donor_paired_gene_effects.csv')
    pd.DataFrame(rows).to_csv(out/'temporal_concordance_summary.csv', index=False)
    pd.concat(genes).to_csv(out/'temporal_concordance_by_gene.csv', index=False)


if __name__ == '__main__':
    main()
