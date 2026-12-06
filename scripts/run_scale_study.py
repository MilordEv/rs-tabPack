#!/usr/bin/env python3
"""Run the California scale study with independent selections.

Each selection uses a shared seed across model counts. Retraining seeds are
shared across cells, so they can be compared in pairs. The summary treats the
selection, not each conditional retraining, as the independent observation.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=int, nargs='+', choices=[16, 32, 64], default=[16, 32, 64])
    parser.add_argument('--main-seeds', type=int, nargs='+', default=[0, 10, 20])
    parser.add_argument('--evaluation-seeds', type=int, default=3)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, help='Optional dedicated output directory')
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or len(set(args.main_seeds)) != len(
        args.main_seeds
    ):
        parser.error('Models and main seeds must be unique')
    if min(args.main_seeds) < 0 or args.evaluation_seeds < 1 or args.threads < 1:
        parser.error('Seeds and counts must be nonnegative / positive')
    if set(args.main_seeds) & set(range(1, args.evaluation_seeds + 1)):
        parser.error('Initial selection seeds must not overlap retraining seeds')

    config = {
        'models': args.models,
        'main_seeds': args.main_seeds,
        'evaluation_seeds': args.evaluation_seeds,
        'device': args.device,
        'threads': args.threads,
        'source_sha256': {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                'scripts/run_scale_study.py',
                'scripts/run_colab_reproduction.py',
                'src/seminar_tabpack.py',
                'vendor/SOURCE.json',
                'data/california/SOURCE.json',
            )
        },
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    args.output = (args.output or ROOT / 'results/scale_study' / fingerprint).resolve()
    lock_path = ROOT / 'results/.scale_study.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another scale study is running in this checkout') from None
        run_study(args, config)


def run_study(args, config):
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'study_config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Output directory belongs to a different study configuration')
    elif any(args.output.iterdir()):
        raise ValueError('Nonempty output directory has no study configuration')
    else:
        tmp = config_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
        tmp.replace(config_path)

    table = args.output / 'per_selection.csv'
    rows_by_cell = {}
    if table.exists():
        with table.open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                key = (int(row['main_seed']), int(row['n_models']))
                if (
                    key in rows_by_cell
                    or key[0] not in args.main_seeds
                    or key[1] not in args.models
                ):
                    raise ValueError('Existing table has duplicate or unexpected cells')
                rows_by_cell[key] = row
    rows = []
    for main_seed in args.main_seeds:
        for n_models in args.models:
            command = [
                sys.executable,
                str(ROOT / 'scripts/run_colab_reproduction.py'),
                '--n-models',
                str(n_models),
                '--main-seed',
                str(main_seed),
                '--evaluation-seeds',
                str(args.evaluation_seeds),
                '--device',
                args.device,
                '--threads',
                str(args.threads),
                '--result-pointer',
                str(args.output / 'completed_run.json'),
            ]
            print(f'Running {n_models} models, selection seed {main_seed}', flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            latest = json.loads((args.output / 'completed_run.json').read_text())
            directory = Path(latest['run_dir'])
            config = json.loads((directory / 'config.json').read_text())
            summary = json.loads((directory / 'summary.json').read_text())
            if (
                config['n_models'] != n_models
                or config['main_seed'] != main_seed
                or summary['status'] != 'passed'
                or summary['quick_test']
                or len(summary['test_rmse_by_seed']) != args.evaluation_seeds
            ):
                raise ValueError(f'Incomplete or mismatched run: {directory}')
            row = {
                'n_models': n_models,
                'main_seed': main_seed,
                'mean_rmse': summary['test_rmse_mean'],
                'conditional_sd': summary['test_rmse_std_ddof0'],
                'main_seconds': summary['main']['wall_seconds'],
                'peak_allocated_mib': summary['main']['peak_cuda_allocated_mib'],
                'peak_reserved_mib': summary['main']['peak_cuda_reserved_mib'],
                'end_mps_current_allocated_mib': summary['main'].get(
                    'end_mps_current_allocated_mib'
                ),
                'end_mps_driver_allocated_mib': summary['main'].get('end_mps_driver_allocated_mib'),
                'run_directory': str(directory),
            }
            rows.append(row)
            rows_by_cell[(main_seed, n_models)] = row
            # Persist every completed cell; if Colab disconnects, individual runs resume.
            temporary = args.output / 'per_selection.csv.tmp'
            with temporary.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows_by_cell[key] for key in sorted(rows_by_cell))
            temporary.replace(table)

    print('\nSelection-level results (mean ± sample SD of conditional means):')
    for n_models in args.models:
        values = [row['mean_rmse'] for row in rows if row['n_models'] == n_models]
        sd = statistics.stdev(values) if len(values) > 1 else float('nan')
        print(f'{n_models:2d}: {statistics.mean(values):.6f} ± {sd:.6f} (n={len(values)})')
    if len(args.models) > 1:
        reference = args.models[0]
        print(f'\nPaired differences versus {reference} models (negative favors alternative):')
        lookup = {(r['main_seed'], r['n_models']): r['mean_rmse'] for r in rows}
        for n_models in args.models[1:]:
            diffs = [
                lookup[(seed, n_models)] - lookup[(seed, reference)] for seed in args.main_seeds
            ]
            print(f'{n_models:2d}: mean {statistics.mean(diffs):+.6f}; per selection {diffs}')


if __name__ == '__main__':
    main()
