"""Render a quantitative grid of the actual temporal endpoints and trajectories."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render(root):
    # The direction scatter and observed days show different aspects of agreement.
    # Double-column, editable type, and a source table for every plotted coordinate.
    plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    sources = [a for a in ['GSE219011', 'GSE194123']
               if (root/f'metrics/{a}/temporal_concordance_summary.csv').is_file()]
    assert sources
    trends = pd.read_csv(root/'data/target_gene_trends.csv')
    fig, axes = plt.subplots(len(sources), 3, figsize=(7.2, 2.45*len(sources)),
                             constrained_layout=True, squeeze=False)
    for row, accession in enumerate(sources):
        src = root/f'metrics/{accession}'
        primary = pd.read_csv(src/'temporal_concordance_summary.csv').iloc[0]
        detail = pd.read_csv(src/'temporal_concordance_by_gene.csv')
        markers = detail.loc[detail.target_programme.eq('Secretory') & detail.evaluable]
        assert len(markers) == primary.n_evaluable and markers.concordant.sum() == primary.n_concordant
        x = trends.loc[trends.cohort.eq('R1-b0') & trends.count_view.eq('Nuclear')]
        x = x.pivot(index='stage', columns='gene_symbol', values='expression_mean')[markers.gene_symbol]
        x = ((x-x.mean())/x.std(ddof=0)).mean(axis=1)
        x.rename('programme_score').to_csv(src/'morph_programme_by_quartile.csv')
        actual = pd.read_csv(src/'programme_by_day.csv')
        a,b,c = axes[row]
        a.plot(range(4), x, 'o-', color='#386A8C', ms=4)
        a.set(xticks=range(4), xticklabels=x.index, xlabel='MORPH pseudotime quartile',
              ylabel='Mean gene z-score', title='Xenium R1 B cells (439 states)')
        b.plot(actual.stage, actual['mean'], 'o-', color='#386A8C', ms=4, lw=1)
        tick_days = [d for d in actual.stage if d >= 1 or d == 0]
        if 1 in tick_days and len(tick_days) > 5:
            tick_days.remove(1)
        b.set(xticks=tick_days, xlabel='Observed culture day', ylabel='Mean gene z-score', title=accession)
        c.axhline(0, color='.72', lw=.7)
        c.axvline(0, color='.72', lw=.7)
        c.scatter(markers.morph_effect, markers.reference_effect, color='#386A8C', s=22)
        c.margins(x=.18, y=.30)
        c.set(xlabel='MORPH endpoint change (SD)', ylabel='Reference change (SD)',
              title=f'{primary.n_concordant}/{primary.n_evaluable} concordant · ρ = {primary.effect_spearman_rho:.2f}\n'
                    f'{primary.n_endpoint_donors} endpoint pairs')
        for col, ax in enumerate([a,b,c]):
            ax.text(-.18, 1.05, chr(97+row*3+col), transform=ax.transAxes, weight='bold', fontsize=9)
    folder = root/'figures'
    folder.mkdir(exist_ok=True)
    for suffix in ['pdf', 'svg', 'png']:
        fig.savefig(folder/f'bcell_external_temporal.{suffix}', dpi=300,
                    metadata={'CreationDate': None, 'ModDate': None} if suffix == 'pdf' else None)
    plt.close(fig)
    for accession, detail_name, summary_name, group, output in [
        ('GSE110021', 'ecm_activation_by_gene.csv', 'ecm_activation_concordance.csv',
         ['cohort', 'day'], 'ecm_reference_validation'),
        ('GSE3893', 'pathology_by_gene.csv', 'pathology_paired_concordance.csv',
         ['platform_policy'], 'malignant_reference_validation'),
    ]:
        directory = root/'metrics'/accession
        if not (directory/summary_name).is_file():
            continue
        summary = pd.read_csv(directory/summary_name)
        detail = pd.read_csv(directory/detail_name)
        fig, axs = plt.subplots(1, len(summary), figsize=(7.2, 2.5), sharey=True,
                                squeeze=False, constrained_layout=True)
        fig.suptitle('External ECM activation comparison' if accession == 'GSE110021'
                     else 'External pathology-stage comparison', fontsize=10)
        for column, (ax, entry) in enumerate(zip(axs.flat, summary.to_dict('records'))):
            selected = detail
            for key in group:
                selected = selected.loc[selected[key].eq(entry[key])]
            assert selected.evaluable.sum() == entry['n_evaluable']
            assert selected.concordant.sum() == entry['n_concordant']
            x = np.arange(len(selected))
            ax.axhline(0, color='.70', lw=.7)
            ax.bar(x, selected.reference_effect, color=np.where(selected.concordant, '#386A8C', '#B46B49'), width=.7)
            ax.set_xticks(x, selected.gene_symbol, rotation=45, ha='right')
            stage = (f"{entry['cohort']} · day {entry['day']}" if accession == 'GSE110021'
                     else {'one_platform_per_tumour': 'Unique tumour pairs',
                           'GPL96_only_GPL570_annotation_missing': 'GPL96 tumour pairs',
                           'GPL570_only_sensitivity': 'GPL570 sensitivity'}[entry['platform_policy']])
            ax.set_title(f"{stage}\n{entry['n_concordant']}/{entry['n_evaluable']} same direction")
            if column == 0:
                ax.set_ylabel('TGF-β effect (SD)' if accession == 'GSE110021' else 'Paired IDC − DCIS (RMA)')
        for suffix in ['pdf','svg','png']:
            fig.savefig(folder/f'{output}.{suffix}', dpi=300,
                        metadata={'CreationDate': None, 'ModDate': None} if suffix == 'pdf' else None)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    render(parser.parse_args().root)
