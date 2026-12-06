#!/usr/bin/env python3
"""Compress three trusted ReLU ensembles using validation only; never train.

The candidates are the checkpoints already selected by the parent activation
study, not its original 16-model pool. Fixed cardinalities are 1, 2, 4 and full.
The exported predictors are checked against saved member predictions on CPU.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import sklearn
import torch

from verify_activation_study import (
    fingerprint,
    load_config_and_markers,
    read_json,
    replay,
    require,
    rmse,
    sha256,
    validate_source_and_data,
)

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [10, 20, 30]
SIZES = [1, 2, 4, 'full']
EXPECTED_PARENT_FINGERPRINT = '35e85c05bbe9420bb78d11f13485dae10ac551cc576d5a5bfde155d163c15b7a'
EXPECTED_ARCHIVE_SHA256 = 'fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0'
VALIDATION_MARGIN = 0.01
PREDICTION_ATOL = 1e-5


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def exact_greedy(members, target, max_size=4):
    """Nested exact-size greedy means; ties use the lowest original column.

    Continue to max_size even if a larger subset has a worse validation score.
    Test arrays are deliberately absent from this function's signature.
    """
    members = np.asarray(members, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    require(members.ndim == 2 and members.shape[0] == len(target), 'Wrong member dimensions')
    require(1 <= max_size <= members.shape[1], 'Requested size exceeds the checkpoint pool')
    require(np.isfinite(members).all() and np.isfinite(target).all(), 'Nonfinite validation values')
    chosen, trace = [], []
    total = np.zeros(len(target), dtype=np.float64)
    for size in range(1, max_size + 1):
        candidates = [column for column in range(members.shape[1]) if column not in chosen]
        scores = [
            float(np.mean(((total + members[:, column]) / size - target) ** 2))
            for column in candidates
        ]
        position = int(np.argmin(scores))
        column, mse = candidates[position], scores[position]
        chosen.append(column)
        total += members[:, column]
        trace.append(
            {
                'size': size,
                'selected_column': column,
                'validation_mse': mse,
                'validation_rmse': float(np.sqrt(mse)),
            }
        )
    return chosen, trace


def select_validation(members, target, seed):
    chosen, trace = exact_greedy(members, target, max_size=4)
    members = np.asarray(members, dtype=np.float64)
    conditions = {str(size): chosen[:size] for size in (1, 2, 4)}
    conditions['full'] = list(range(members.shape[1]))
    scores = {
        label: rmse(target, members[:, columns].mean(axis=1))
        for label, columns in conditions.items()
    }
    policy = next(
        label
        for label in ('1', '2', '4', 'full')
        if scores[label] <= scores['full'] * (1 + VALIDATION_MARGIN)
    )
    return {
        'selection_seed': seed,
        'candidate_count': members.shape[1],
        'greedy_columns': chosen,
        'greedy_trace': trace,
        'full_validation_rmse': scores['full'],
        'conditions': conditions,
        'validation_rmse_by_size': scores,
        'validation_policy_size_label': policy,
    }


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_parent_evidence(run, data_root, output):
    """Preserve enough original evidence for verification without Colab access."""
    for name in (
        'config.json',
        'summary.json',
        'metrics.csv',
        'experiment-complete.json',
        'inputs-complete.json',
        'data_shapes.json',
        'initial_hyperparameters.json',
    ):
        copy_file(run / name, output / 'parent_evidence' / name)
    copy_file(run / 'preprocessing.pt', output / 'preprocessing.pt')
    for seed in SEEDS:
        for name in (
            'row.json',
            'predictions.npz',
            'run-complete.json',
            'ensemble_history.json',
            'model_history.json',
        ):
            relative = Path('relu') / f'seed-{seed}' / name
            copy_file(run / relative, output / 'parent_evidence' / relative)
    shutil.copytree(
        run / 'source_snapshot',
        output / 'source_snapshot',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
    )
    for name in (
        'run_compression_study.py',
        'verify_activation_study.py',
        'verify_compression_study.py',
        'summarize_compression_study.py',
    ):
        copy_file(ROOT / 'scripts' / name, output / 'source_snapshot/scripts' / name)
    copy_file(
        ROOT / 'docs/COMPRESSION_PROTOCOL.md',
        output / 'source_snapshot/docs/COMPRESSION_PROTOCOL.md',
    )
    for path in sorted(data_root.iterdir()):
        if path.is_file():
            copy_file(path, output / 'data/california' / path.name)


def prepare_features(data_root, preprocessing, split):
    raw = np.load(data_root / f'X_num_{split}.npy', allow_pickle=False)
    values = preprocessing['transformer'].transform(raw)
    values = np.nan_to_num(values).astype(np.float32)
    return torch.from_numpy(values[:, preprocessing['keep_features']].copy())


def compressed_payload(parent, columns):
    """Export actual smaller weights, repacking to the selected models' bounds."""
    from own_training import EnsemblePredictor
    from tabpack_own import PackedMLP

    parent_pack = parent['predictor'].model_pack
    members = [parent_pack.export_member(column).cpu().eval() for column in columns]
    predictor = EnsemblePredictor(PackedMLP.from_members(members)).cpu().eval()
    predictor.requires_grad_(False)
    return {
        'predictor': predictor,
        'hyperparameters': [copy.deepcopy(parent['hyperparameters'][i]) for i in columns],
        'shape_bounds': copy.deepcopy(predictor.model_pack.shape_bounds),
        'selected_indices': [parent['selected_indices'][i] for i in columns],
        'member_steps': [parent['member_steps'][i] for i in columns],
    }


def execute(args):
    run, data_root, output = (
        args.parent_run.resolve(),
        args.data_root.resolve(),
        args.output.resolve(),
    )
    require(
        not output.exists(), 'Output already exists; use a new directory, never overwrite evidence'
    )
    require(
        sha256(args.parent_archive) == EXPECTED_ARCHIVE_SHA256, 'Parent archive checksum differs'
    )
    require(
        sha256(ROOT / 'docs/COMPRESSION_PROTOCOL.md')
        == 'b77607dea148c9ebf6867e5a8073bae3b07c6210d7d856d89eefb568ac12b399',
        'Frozen compression protocol changed',
    )
    parent_config, parent_fp, parent_rows, _ = load_config_and_markers(run)
    require(
        parent_fp == EXPECTED_PARENT_FINGERPRINT,
        'This bounded study requires the frozen parent run',
    )
    require(
        not parent_config['quick']
        and parent_config['n_models'] == 16
        and parent_config['width'] == 384
        and parent_config['selection_seeds'] == SEEDS,
        'Unexpected parent study settings',
    )
    validate_source_and_data(run, parent_config, run / 'source_snapshot', data_root)
    torch.set_num_threads(args.threads)
    output.mkdir(parents=True)
    copy_parent_evidence(run, data_root, output)
    source_root = output / 'source_snapshot'
    config = {
        'artifact_schema': 1,
        'study': 'posthoc_checkpoint_compression',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seeds': SEEDS,
        'sizes': SIZES,
        'activation': 'relu',
        'parent_fingerprint': parent_fp,
        'parent_archive_sha256': EXPECTED_ARCHIVE_SHA256,
        'parent_config_sha256': sha256(run / 'config.json'),
        'parent_run': str(run),
        'protocol_sha256': sha256(ROOT / 'docs/COMPRESSION_PROTOCOL.md'),
        'candidate_scope': 'Final selected checkpoints of the parent ReLU ensembles only',
        'selection_algorithm': 'Exact-cardinality forward greedy without replacement; float64 validation MSE; ties choose lowest original column index; no early stop',
        'validation_margin': VALIDATION_MARGIN,
        'prediction_atol': PREDICTION_ATOL,
        'policy': 'Smallest of 1,2,4,full within 1% of full validation RMSE; descriptive, not a statistical equivalence test',
        'metric_prediction': 'Float64 mean of stored parent GPU member predictions; exported CPU predictions checked separately',
        'training_runs': 0,
        'latency_measured': False,
        'gpu_peak_memory_measured': False,
        'source_hashes': {
            str(p.relative_to(source_root)): sha256(p)
            for p in sorted(source_root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts
        },
        'environment': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'torch': torch.__version__,
            'sklearn': sklearn.__version__,
            'device': 'cpu',
            'threads': args.threads,
        },
    }
    fp = fingerprint(config)
    write_json(output / 'config.json', config)

    # All decisions for all seeds are frozen before opening any test array.
    selected = []
    canonical_val_y = np.load(data_root / 'Y_val.npy', allow_pickle=False).reshape(-1)
    for seed in SEEDS:
        with np.load(
            run / 'relu' / f'seed-{seed}' / 'predictions.npz', allow_pickle=False
        ) as saved:
            y_val = saved['y_true_val'].reshape(-1)
            require(
                np.array_equal(y_val, canonical_val_y),
                'Validation labels differ from canonical data',
            )
            choice = select_validation(saved['member_pred_val'], y_val, seed)
            original_row = parent_rows[('relu', seed)]
            choice['condition_metadata'] = {
                label: {
                    'selected_columns': columns,
                    'original_model_ids': [original_row['selected_indices'][i] for i in columns],
                    'member_steps': [original_row['member_steps'][i] for i in columns],
                }
                for label, columns in choice['conditions'].items()
            }
            selected.append(choice)
    selection = {
        'fingerprint': fp,
        'selection_rule': config['selection_algorithm'],
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'seeds': selected,
    }
    write_json(output / 'selection.json', selection)
    selection_sha = sha256(output / 'selection.json')

    preprocessing = torch.load(output / 'preprocessing.pt', map_location='cpu', weights_only=False)
    features = {
        split: prepare_features(data_root, preprocessing, split) for split in ('val', 'test')
    }
    labels = {
        split: np.load(data_root / f'Y_{split}.npy', allow_pickle=False).reshape(-1)
        for split in ('val', 'test')
    }
    rows = []
    for choice in selected:
        seed = choice['selection_seed']
        parent_dir = run / 'relu' / f'seed-{seed}'
        parent = torch.load(parent_dir / 'predictor.pt', map_location='cpu', weights_only=False)
        parent['predictor'].cpu().eval()
        pack = parent['predictor'].model_pack
        parent_row = parent_rows[('relu', seed)]
        require(
            parent['selected_indices'] == parent_row['selected_indices']
            and parent['member_steps'] == parent_row['member_steps'],
            'Parent checkpoint metadata mismatch',
        )
        full_logical, full_physical = pack.parameter_count(), pack.parameter_count(logical=False)
        with np.load(parent_dir / 'predictions.npz', allow_pickle=False) as saved:
            parent_members = {
                split: np.asarray(saved[f'member_pred_{split}'], dtype=np.float64)
                for split in ('val', 'test')
            }
            full_rmse = {}
            for split in ('val', 'test'):
                require(
                    np.array_equal(saved[f'y_true_{split}'].reshape(-1), labels[split]),
                    f'Canonical {split} labels differ',
                )
                full_rmse[split] = rmse(labels[split], parent_members[split].mean(axis=1))
            for size_label, columns in choice['conditions'].items():
                relative = Path(f'seed-{seed}') / (
                    'full' if size_label == 'full' else f'k-{size_label}'
                )
                directory = output / relative
                directory.mkdir(parents=True)
                model_path = directory / 'predictor.pt'
                if size_label == 'full':
                    copy_file(parent_dir / 'predictor.pt', model_path)
                else:
                    torch.save(compressed_payload(parent, columns), model_path)
                # Replay the serialized artifact, not merely the in-memory object.
                model = torch.load(model_path, map_location='cpu', weights_only=False)
                arrays, scores, replay_scores, differences = {}, {}, {}, {}
                for split in ('val', 'test'):
                    reference = parent_members[split][:, columns].mean(axis=1)
                    predicted, individual = replay(
                        model, features[split], preprocessing, torch.device('cpu')
                    )
                    difference = float(np.max(np.abs(predicted.astype(np.float64) - reference)))
                    member_difference = float(
                        np.max(
                            np.abs(
                                individual.astype(np.float64) - parent_members[split][:, columns]
                            )
                        )
                    )
                    require(
                        difference <= PREDICTION_ATOL and member_difference <= PREDICTION_ATOL,
                        f'Exported predictor differs: seed {seed}, size {size_label}, {split}',
                    )
                    arrays.update(
                        {
                            f'y_true_{split}': labels[split],
                            f'reference_pred_{split}': reference,
                            f'y_pred_{split}': predicted,
                        }
                    )
                    scores[split], replay_scores[split] = rmse(labels[split], reference), rmse(
                        labels[split], predicted
                    )
                    differences[split] = difference
                    differences[f'member_{split}'] = member_difference
                require(
                    abs(scores['val'] - choice['validation_rmse_by_size'][size_label]) <= 1e-12,
                    'Frozen validation selection differs',
                )
                logical = model['predictor'].model_pack.parameter_count()
                physical = model['predictor'].model_pack.parameter_count(logical=False)
                row = {
                    'fingerprint': fp,
                    'selection_seed': seed,
                    'size_label': size_label,
                    'artifact_dir': str(relative),
                    'n_members': len(columns),
                    'selected_columns': columns,
                    'original_model_ids': model['selected_indices'],
                    'member_steps': model['member_steps'],
                    'unique_original_models': len(set(model['selected_indices'])),
                    'rmse_val': scores['val'],
                    'rmse_test': scores['test'],
                    'full_rmse_val': full_rmse['val'],
                    'full_rmse_test': full_rmse['test'],
                    'original_parent_rmse_val': parent_row['rmse_val'],
                    'original_parent_rmse_test': parent_row['rmse_test'],
                    'delta_test_rmse': scores['test'] - full_rmse['test'],
                    'relative_test_rmse_change': scores['test'] / full_rmse['test'] - 1,
                    'logical_parameters': logical,
                    'physical_parameters': physical,
                    'full_logical_parameters': full_logical,
                    'full_physical_parameters': full_physical,
                    'logical_parameter_ratio': logical / full_logical,
                    'physical_parameter_ratio': physical / full_physical,
                    'serialized_bytes': model_path.stat().st_size,
                    'full_serialized_bytes': (parent_dir / 'predictor.pt').stat().st_size,
                    'validation_policy_selected': size_label
                    == choice['validation_policy_size_label'],
                    'replay_rmse_val': replay_scores['val'],
                    'replay_rmse_test': replay_scores['test'],
                    **{f'max_replay_difference_{key}': value for key, value in differences.items()},
                }
                np.savez_compressed(directory / 'predictions.npz', **arrays)
                write_json(directory / 'row.json', row)
                rows.append(row)
                print(f'Seed {seed}, {size_label}: exported and CPU replay passed', flush=True)
        del parent
    require(
        sha256(output / 'selection.json') == selection_sha,
        'Selection changed after test evaluation',
    )
    summary = {
        'status': 'complete',
        'fingerprint': fp,
        'selection_sha256': selection_sha,
        'completed_conditions': len(rows),
        'training_runs': 0,
        'parent_training_cost_recovered': False,
        'rows': rows,
    }
    write_json(output / 'summary.json', summary)
    scalar_rows = [
        {key: value for key, value in row.items() if not isinstance(value, (list, dict))}
        for row in rows
    ]
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)
    files = {
        str(path.relative_to(output)): sha256(path)
        for path in sorted(output.rglob('*'))
        if path.is_file() and '__pycache__' not in path.parts
    }
    write_json(output / 'complete.json', {'fingerprint': fp, 'files': files})
    print(
        json.dumps(
            {
                'status': 'complete',
                'output': str(output),
                'conditions': len(rows),
                'fingerprint': fp,
                'training_runs': 0,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-run', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--parent-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    require(args.threads >= 1, 'Threads must be positive')
    execute(args)


if __name__ == '__main__':
    main()
