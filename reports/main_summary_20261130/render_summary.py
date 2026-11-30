"""Rebuild a compact descriptive figure from committed, verified evidence.

No training, archive loading, or test-based selection is performed here.
The input table is produced by scripts/audit_main_archives.py directly from
verified original archives. This renderer does not replace that audit.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'reports/reproducibility_20261130/main_results.csv'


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


if __name__ == '__main__':
    main()
