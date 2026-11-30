"""Rebuild a compact descriptive figure from committed, verified evidence.

No training, archive loading, or test-based selection is performed here.
The input table is produced by scripts/audit_main_archives.py directly from
verified original archives. This renderer does not replace that audit.
An optional locally verified Higgs follow-up is kept in a separate figure
and aggregate section; the historical table and figure are not replaced.
"""
from pathlib import Path
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'reports/reproducibility_20261130/main_results.csv'
FOLLOWUP_SOURCE = ROOT / 'reports/higgs_additional_20261130/analysis.json'


def load_followup(historical):
    """Read the importer's completed evidence, without pooling either selection."""
    if not FOLLOWUP_SOURCE.exists():
        return None
    analysis = json.loads(FOLLOWUP_SOURCE.read_text())
    for key, device in [('cpu_verification', 'cpu'), ('gpu_verification', 'cuda')]:
        verification = analysis[key]
        if (verification['status'] != 'passed' or verification['device'] != device
                or verification['predictors_verified'] != 6 or verification['smoke'] is not False):
            raise ValueError(f'Follow-up lacks completed six-predictor {device} verification')
    selections = sorted(analysis['new'], key=lambda row: row['n_models'])
    if ([row['n_models'] for row in selections] != [16, 64]
            or any(row['main_seed'] != 10 or row['provenance'] != 'new_main_seed_10'
                   for row in selections)):
        raise ValueError('Expected exactly the separate main-seed-10 N16/N64 pair')
    rows = [{
        'models': row['n_models'], 'main_seed': row['main_seed'],
        'mean': row['mean_accuracy'], 'sd': row['conditional_sd_ddof0'],
        'seconds': row['main_training_seconds'], 'memory': row['main_peak_allocated_mib'],
    } for row in selections]
    for row in rows:
        if (not all(math.isfinite(row[key]) for key in ('mean', 'sd', 'seconds', 'memory'))
                or not 0 <= row['mean'] <= 1 or row['sd'] < 0
                or row['seconds'] <= 0 or row['memory'] <= 0):
            raise ValueError('Invalid follow-up metric or cost')
    new_delta = rows[1]['mean'] - rows[0]['mean']
    effect = analysis['paired_effect']
    if (effect['main_seed'] != 10
            or not math.isclose(new_delta, effect['mean_accuracy_n64_minus_n16'], abs_tol=1e-12)):
        raise ValueError('Follow-up paired effect differs from selection means')
    old = {row['models']: row for row in historical}
    return {
        'source': str(FOLLOWUP_SOURCE.relative_to(ROOT)),
        'source_sha256': hashlib.sha256(FOLLOWUP_SOURCE.read_bytes()).hexdigest(),
        'archive': analysis['archive'],
        'selections': rows,
        'paired_effects_separate': [
            {'main_seed': 0, 'provenance': 'historical_main_seed_0',
             'mean_accuracy_n64_minus_n16': old[64]['mean'] - old[16]['mean'],
             'difference_percentage_points': 100 * (old[64]['mean'] - old[16]['mean'])},
            {'main_seed': 10, 'provenance': 'new_main_seed_10',
             'mean_accuracy_n64_minus_n16': new_delta,
             'difference_percentage_points': 100 * new_delta},
        ],
        'new_pair_cost_ratios': {key: effect[key] for key in (
            'main_time_ratio_n64_over_n16', 'total_time_ratio_n64_over_n16',
            'main_memory_ratio_n64_over_n16')},
        'interpretation': (
            'Two separate selections for N16/N64; only historical seed 0 has N32. '
            'Source/environment provenance differs: no pooled mean or SD. '
            'Bars show population SD over three conditional retrainings, not selection uncertainty. '
            'Costs are normalized within each session. Two seeds do not establish significance.'),
    }


def render_followup(historical, followup):
    """Show each source in its own panels, with common quality/cost axis limits."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True,
                             sharey='row')
    series = [(historical, 'Historical selection seed 0', '#307d62'),
              (followup['selections'], 'Follow-up selection seed 10', '#173f67')]
    for column, (rows, title, color) in enumerate(series):
        sizes = [row['models'] for row in rows]
        quality, cost = axes[:, column]
        quality.errorbar(sizes, [row['mean'] for row in rows],
                         yerr=[row['sd'] for row in rows], fmt='o-',
                         color=color, capsize=4, lw=2)
        delta = followup['paired_effects_separate'][column]['difference_percentage_points']
        quality.set(title=f'{title}\nN64 - N16: {delta:+.4f} percentage points',
                    ylabel='Test accuracy (higher is better)')
        for key, label, line_color, style in [
                ('seconds', 'Main training time', '#ae5733', 'o-'),
                ('memory', 'Main peak allocated memory', '#7755a3', 's--')]:
            cost.plot(sizes, [row[key] / rows[0][key] for row in rows],
                      style, color=line_color, label=label)
        cost.set(title='Main-stage cost within this session', ylabel='Ratio to N=16',
                 xlabel='Initial candidate count N')
        cost.legend(fontsize=8)
    axes[0, 1].text(.03, .04, 'N32 not measured for seed 10',
                    transform=axes[0, 1].transAxes, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([16, 32, 64])
        ax.grid(alpha=.18)
    fig.suptitle('Higgs follow-up: separate source/environment provenance; no pooling\n'
                 'Bars: conditional retraining SD. Two selections do not establish significance.',
                 fontsize=12)
    path = OUT / 'higgs_followup_quality_cost.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(path)


def main():
    with SOURCE.open(newline='') as stream:
        records = [{
            'dataset': row['dataset'], 'models': int(row['n_models']),
            'main_seed': int(row['main_seed']), 'mean': float(row['mean']),
            'sd': float(row['conditional_sd_ddof0']),
            'seconds': float(row['main_training_seconds']),
            'memory': float(row['main_peak_allocated_mib']),
        } for row in csv.DictReader(stream)]
    sizes = [16, 32, 64]
    california = [row for row in records if row['dataset'] == 'California' and row['main_seed'] in (10, 20)]
    higgs = sorted((row for row in records if row['dataset'] == 'Higgs'), key=lambda row: row['models'])
    assert len(california) == 6 and len(higgs) == 3
    ca_means = [{key: float(np.mean([row[key] for row in california if row['models'] == n]))
                 for key in ('mean', 'seconds', 'memory')} | {'models': n}
                for n in sizes]
    summary = {
        'source': str(SOURCE.relative_to(ROOT)),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'california': ca_means,
        'higgs': [{key: row[key] for key in ('models', 'main_seed', 'mean', 'sd', 'seconds', 'memory')}
                  for row in higgs],
        'interpretation': {
            'california': 'Means of two complete selection-level series (10, 20), each conditional on 3 retrainings.',
            'higgs': 'One selection per N; SD is over 3 conditional retrainings, not independent selections.',
            'cost': 'Main selection only. Ratios of within-dataset means; no cross-device timing comparisons.',
        },
    }
    followup = load_followup(higgs)
    if followup is not None:
        summary['higgs_followup_separate'] = followup
    (OUT / 'aggregate.json').write_text(json.dumps(summary, indent=2) + '\n')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for seed, color in [(10, '#88abc9'), (20, '#b9d5e8')]:
        rows = sorted((r for r in california if r['main_seed'] == seed), key=lambda r: r['models'])
        axes[0, 0].plot(sizes, [r['mean'] for r in rows], 'o--', color=color, label=f'Selection seed {seed}')
    axes[0, 0].plot(sizes, [r['mean'] for r in ca_means], 'o-', color='#173f67', lw=2.5, label='Mean of two selections')
    axes[0, 0].set(title='California Housing: lower RMSE is better', ylabel='Test RMSE')
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].errorbar(sizes, [r['mean'] for r in higgs], yerr=[r['sd'] for r in higgs],
                        fmt='o-', color='#307d62', capsize=4, lw=2)
    axes[0, 1].set(title='Higgs Small: higher accuracy is better', ylabel='Test accuracy')
    axes[0, 1].text(.03, .96, 'One selection per N\nBars: conditional population SD',
                    transform=axes[0, 1].transAxes, va='top', fontsize=9)
    for ax, rows, title in [(axes[1, 0], ca_means, 'California: main-stage cost'),
                             (axes[1, 1], higgs, 'Higgs: main-stage cost')]:
        for key, label, color, style in [('seconds', 'Training time', '#ae5733', 'o-'),
                                        ('memory', 'Peak allocated memory', '#7755a3', 's--')]:
            ax.plot(sizes, [r[key] / rows[0][key] for r in rows], style, color=color, label=label)
        ax.set(title=title, ylabel='Ratio to N=16', xlabel='Initial candidate count N')
        ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(sizes)
        ax.grid(alpha=.18)
    fig.suptitle('Existing T4 model-count study — descriptive results\nSeparate from architecture extensions and the new Higgs follow-up', fontsize=13)
    fig.savefig(OUT / 'main_quality_cost.png', dpi=180, facecolor='white')
    plt.close(fig)
    print(OUT / 'main_quality_cost.png')
    if followup is not None:
        render_followup(higgs, followup)


if __name__ == '__main__':
    main()
