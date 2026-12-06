#!/usr/bin/env python3
"""Regenerate the reported checkpoint tables from saved per-seed results."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def population_summary(values):
    if len(values) != 3:
        raise ValueError(f'Expected three seeds, got {len(values)}')
    return statistics.mean(values), statistics.pstdev(values)


def main():
    print('California Housing — test RMSE (lower is better)')
    print(
        '| Base models | Seed 1 | Seed 2 | Seed 3 | Mean ± population SD | Main time | GPU peak |'
    )
    print('|---:|---:|---:|---:|---:|---:|---:|')
    runs = list((ROOT / 'results/california').glob('full-*'))
    if len(runs) != 2:
        raise ValueError(f'Expected two California runs, got {len(runs)}')
    runs.sort(key=lambda run: json.loads((run / 'config.json').read_text())['n_models'])
    for run in runs:
        config = json.loads((run / 'config.json').read_text())
        summary = json.loads((run / 'summary.json').read_text())
        records = sorted(summary['test_rmse_by_seed'], key=lambda x: x['seed'])
        if [x['seed'] for x in records] != [1, 2, 3]:
            raise ValueError(f'Unexpected seeds in {run.name}')
        vals = [x['test_rmse'] for x in records]
        mean, sd = population_summary(vals)
        if not (
            math.isclose(mean, summary['test_rmse_mean'], abs_tol=1e-12)
            and math.isclose(sd, summary['test_rmse_std_ddof0'], abs_tol=1e-12)
        ):
            raise ValueError(f'Summary does not match seed records: {run.name}')
        main = summary['main']
        formatted = ' | '.join(f'{x:.6f}' for x in vals)
        print(
            f"| {config['n_models']} | {formatted} | {mean:.6f} ± {sd:.6f} | {main['wall_seconds']:.1f} s | {main['peak_cuda_allocated_mib']:.0f} MiB |"
        )
    h = json.loads((ROOT / 'results/higgs/summary.json').read_text())
    records = sorted(h['seed_results'], key=lambda x: x['seed'])
    if [x['seed'] for x in records] != [1, 2, 3]:
        raise ValueError('Unexpected Higgs seeds')
    vals = [x['accuracy'] for x in records]
    mean, sd = population_summary(vals)
    print('\nHiggs Small — test accuracy (higher is better); transcribed summary only')
    print(
        '| Base models | Seed 1 | Seed 2 | Seed 3 | Mean ± population SD | Main time | GPU peak |'
    )
    print('|---:|---:|---:|---:|---:|---:|---:|')
    formatted = ' | '.join(f'{x:.5f}' for x in vals)
    print(
        f"| {h['models']} | {formatted} | {mean:.5f} ± {sd:.5f} | {h['main_seconds']:.1f} s | {h['main_gpu_allocated_mib']:.0f} MiB |"
    )


if __name__ == '__main__':
    main()
