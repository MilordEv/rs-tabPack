#!/usr/bin/env python3
"""Independently check and replay a trusted post-hoc checkpoint-compression bundle.

No fitting is performed. Pickled models are loaded only after the bundle and
parent source hashes have been checked; use trusted project artifacts only.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

SIZES = ('1', '2', '4', 'full')
SEEDS = (10, 20, 30)
EXPECTED_PARENT = '35e85c05bbe9420bb78d11f13485dae10ac551cc576d5a5bfde155d163c15b7a'
EXPECTED_ARCHIVE = 'fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0'
EXPECTED_PROTOCOL = 'b77607dea148c9ebf6867e5a8073bae3b07c6210d7d856d89eefb568ac12b399'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def safe_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f'Unsafe path: {relative}')
    return path


def rmse(y, prediction):
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    require(
        y.shape == prediction.shape and np.isfinite(y).all() and np.isfinite(prediction).all(),
        'RMSE requires equal finite arrays',
    )
    return float(np.sqrt(np.mean((prediction - y) ** 2)))


def close(actual, expected, label, atol=1e-12):
    require(
        np.isfinite(actual).all()
        and np.isfinite(expected).all()
        and np.allclose(actual, expected, rtol=0, atol=atol),
        f'{label} differs',
    )


def independent_selection(members, labels, margin=0.01):
    """A deliberately simple candidate-by-candidate exact-K reference algorithm."""
    matrix = np.asarray(members, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    require(
        matrix.ndim == 2 and matrix.shape[0] == len(labels) and matrix.shape[1] >= 4,
        'Need at least four checkpoint columns matching validation labels',
    )
    require(np.isfinite(matrix).all() and np.isfinite(labels).all(), 'Nonfinite validation input')
    selected, trace = [], []
    for size in range(1, 5):
        candidates = []
        for column in range(matrix.shape[1]):
            if column in selected:
                continue
            prediction = matrix[:, selected + [column]].mean(axis=1)
            mse = float(np.mean((prediction - labels) ** 2))
            candidates.append((mse, column))
        score, column = min(candidates)  # Exact ties use the original column index.
        selected.append(column)
        trace.append(
            {
                'size': size,
                'selected_column': column,
                'validation_mse': score,
                'validation_rmse': float(np.sqrt(score)),
            }
        )
    conditions = {str(k): selected[:k] for k in (1, 2, 4)}
    conditions['full'] = list(range(matrix.shape[1]))
    scores = {
        name: rmse(labels, matrix[:, columns].mean(axis=1)) for name, columns in conditions.items()
    }
    policy = next(name for name in SIZES if scores[name] <= scores['full'] * (1 + margin))
    return {
        'candidate_count': matrix.shape[1],
        'greedy_columns': selected,
        'greedy_trace': trace,
        'conditions': conditions,
        'validation_rmse_by_size': scores,
        'full_validation_rmse': scores['full'],
        'validation_policy_size_label': policy,
    }


def check_selection(record, members, labels, margin=0.01):
    expected = independent_selection(members, labels, margin)
    for name in ('candidate_count', 'greedy_columns', 'conditions', 'validation_policy_size_label'):
        require(record[name] == expected[name], f'Validation selection {name} differs')
    close(record['full_validation_rmse'], expected['full_validation_rmse'], 'Full validation RMSE')
    require(set(record['validation_rmse_by_size']) == set(SIZES), 'Wrong validation sizes')
    for name in SIZES:
        close(
            record['validation_rmse_by_size'][name],
            expected['validation_rmse_by_size'][name],
            f'Validation RMSE {name}',
        )
    require(len(record['greedy_trace']) == 4, 'Incomplete greedy trace')
    for actual, reference in zip(record['greedy_trace'], expected['greedy_trace'], strict=True):
        require(
            actual['size'] == reference['size']
            and actual['selected_column'] == reference['selected_column'],
            'Greedy step identity differs',
        )
        for name in ('validation_mse', 'validation_rmse'):
            close(actual[name], reference[name], f'Greedy {name}')
    return expected


def check_manifest(root, config):
    marker = read_json(root / 'complete.json')
    require(marker['fingerprint'] == fingerprint(config), 'Foreign bundle fingerprint')
    hashes = marker.get('files', {})
    required = {'config.json', 'selection.json', 'summary.json', 'metrics.csv', 'preprocessing.pt'}
    for seed in SEEDS:
        for size in SIZES:
            folder = f'seed-{seed}/' + ('full' if size == 'full' else f'k-{size}')
            required.update(
                f'{folder}/{name}' for name in ('row.json', 'predictor.pt', 'predictions.npz')
            )
    require(required <= set(hashes), 'Incomplete bundle manifest')
    for name, expected in hashes.items():
        path = safe_path(root, name)
        require(path.is_file() and sha256(path) == expected, f'Bundle hash differs: {name}')
    return hashes


def load_evidence(root):
    config = read_json(root / 'config.json')
    require(
        config['artifact_schema'] == 1 and config['study'] == 'posthoc_checkpoint_compression',
        'Wrong study',
    )
    require(
        config['seeds'] == list(SEEDS) and list(map(str, config['sizes'])) == list(SIZES),
        'Unexpected grid',
    )
    require(
        config['parent_fingerprint'] == EXPECTED_PARENT
        and config['parent_archive_sha256'] == EXPECTED_ARCHIVE,
        'Unexpected frozen parent identity',
    )
    require(
        config['protocol_sha256'] == EXPECTED_PROTOCOL
        and sha256(root / 'source_snapshot/docs/COMPRESSION_PROTOCOL.md') == EXPECTED_PROTOCOL,
        'Frozen protocol differs',
    )
    require(
        config['validation_margin'] == 0.01 and config['prediction_atol'] == 1e-5,
        'Protocol thresholds differ',
    )
    hashes = check_manifest(root, config)
    selection = read_json(root / 'selection.json')
    summary = read_json(root / 'summary.json')
    fp = fingerprint(config)
    require(
        selection['fingerprint'] == fp and summary['fingerprint'] == fp,
        'Foreign result fingerprint',
    )
    require(
        summary['status'] == 'complete'
        and summary['completed_conditions'] == 12
        and summary['training_runs'] == 0,
        'Incomplete study or unexpected training',
    )
    require(
        summary['selection_sha256'] == sha256(root / 'selection.json'), 'Selection digest differs'
    )
    selection_rows = {item['selection_seed']: item for item in selection['seeds']}
    require(
        len(selection_rows) == len(selection['seeds']) == 3 and set(selection_rows) == set(SEEDS),
        'Wrong selection seeds',
    )
    rows = {(r['selection_seed'], r['size_label']): r for r in summary['rows']}
    require(
        len(rows) == len(summary['rows']) == 12
        and set(rows) == {(s, k) for s in SEEDS for k in SIZES},
        'Wrong result grid',
    )
    for key, row in rows.items():
        expected_dir = f'seed-{key[0]}/' + ('full' if key[1] == 'full' else f'k-{key[1]}')
        require(row['artifact_dir'] == expected_dir, 'Unexpected artifact path')
        require(row == read_json(root / expected_dir / 'row.json'), 'Row and summary disagree')
    with (root / 'metrics.csv').open(newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    require(len(csv_rows) == 12, 'Incomplete metrics CSV')
    require(
        {(int(r['selection_seed']), r['size_label']) for r in csv_rows} == set(rows),
        'Metrics CSV keys differ',
    )
    for csv_row in csv_rows:
        row = rows[(int(csv_row['selection_seed']), csv_row['size_label'])]
        for field in (
            'rmse_val',
            'rmse_test',
            'logical_parameters',
            'physical_parameters',
            'serialized_bytes',
            'full_logical_parameters',
            'full_physical_parameters',
            'full_serialized_bytes',
            'logical_parameter_ratio',
            'physical_parameter_ratio',
            'relative_test_rmse_change',
            'unique_original_models',
        ):
            close(float(csv_row[field]), row[field], f'Metrics CSV {field}')
    return config, selection_rows, rows, hashes


def check_canonical_labels(canonical, saved, parent):
    require(
        np.array_equal(canonical, saved) and np.array_equal(canonical, parent),
        'Canonical labels differ',
    )


def validate_parent(root, config):
    parent = root / 'parent_evidence'
    parent_config = read_json(parent / 'config.json')
    parent_fp = fingerprint(parent_config)
    require(
        parent_fp == config['parent_fingerprint']
        and sha256(parent / 'config.json') == config['parent_config_sha256'],
        'Parent configuration identity differs',
    )
    require(
        parent_config['study'] == 'activation_full_selection' and not parent_config['quick'],
        'Not the full parent study',
    )
    summary = read_json(parent / 'summary.json')
    require(
        summary['status'] == 'complete' and summary['fingerprint'] == parent_fp, 'Incomplete parent'
    )
    marker = read_json(parent / 'experiment-complete.json')
    require(
        marker['fingerprint'] == parent_fp
        and set(marker['files']) == {'config.json', 'summary.json', 'metrics.csv'},
        'Parent experiment manifest differs',
    )
    for name, digest in marker['files'].items():
        require(
            sha256(safe_path(parent, name)) == digest, f'Parent experiment hash differs: {name}'
        )
    inputs = read_json(parent / 'inputs-complete.json')
    require(
        inputs['fingerprint'] == parent_fp
        and set(inputs['files'])
        == {'preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json'},
        'Parent inputs manifest differs',
    )
    for name, digest in inputs['files'].items():
        path = root / name if name == 'preprocessing.pt' else safe_path(parent, name)
        require(sha256(path) == digest, f'Parent input differs: {name}')
    parent_rows = {(r['activation'], r['selection_seed']): r for r in summary['rows']}
    for seed in SEEDS:
        directory = parent / 'relu' / f'seed-{seed}'
        row = read_json(directory / 'row.json')
        require(row == parent_rows[('relu', seed)], 'Parent row differs')
        marker = read_json(directory / 'run-complete.json')
        require(marker['fingerprint'] == parent_fp, 'Parent run fingerprint differs')
        require(
            set(marker['files'])
            == {
                'row.json',
                'predictions.npz',
                'predictor.pt',
                'ensemble_history.json',
                'model_history.json',
            },
            'Parent run manifest differs',
        )
        for name in ('row.json', 'predictions.npz', 'ensemble_history.json', 'model_history.json'):
            require(marker['files'][name] == sha256(directory / name), f'Parent {name} differs')
        require(
            marker['files']['predictor.pt'] == sha256(root / f'seed-{seed}/full/predictor.pt'),
            'Full predictor is not the unchanged parent predictor',
        )
    source = root / 'source_snapshot'
    for name, digest in config['source_hashes'].items():
        require(sha256(safe_path(source, name)) == digest, f'Compression source differs: {name}')
    for name, digest in parent_config['source_hashes'].items():
        require(
            sha256(safe_path(source, name)) == digest, f'Parent training source differs: {name}'
        )
    upstream = read_json(source / 'vendor/SOURCE.json')
    require(
        upstream['commit'] == parent_config['sources']['code_commit'], 'Upstream revision differs'
    )
    for item in upstream['files']:
        raw = safe_path(source, 'vendor/tabpack/' + item['path']).read_bytes()
        blob = b'blob ' + str(len(raw)).encode() + b'\0' + raw
        require(hashlib.sha1(blob).hexdigest() == item['git_blob_sha1'], 'Upstream source differs')
    provenance = read_json(source / 'data/california/SOURCE.json')
    require(
        provenance['hf_revision'] == parent_config['sources']['data_revision'],
        'Data revision differs',
    )
    for item in provenance['files']:
        path = root / 'data/california' / Path(item['path']).name
        require(
            path.stat().st_size == item['size'] and sha256(path) == item['sha256'],
            'Canonical data differs',
        )
    return parent_config, parent_rows, source


def load_model_modules(source):
    sys.path[:0] = [
        str(source / 'src'),
        str(source / 'vendor/tabpack/src'),
        str(source / 'scripts'),
    ]
    for name in ('tabpack_own', 'own_training', 'seminar_tabpack'):
        module = importlib.import_module(name)
        require(
            Path(module.__file__).resolve().is_relative_to(source.resolve()),
            f'Unverified imported module: {name}',
        )


def replay(predictor, features, preprocessing):
    import torch

    chunks, members = [], []
    with torch.inference_mode():
        for batch in features.split(512):
            packed = predictor.model_pack(batch)
            chunks.append(packed.mean(dim=0).detach().cpu().numpy().reshape(-1))
            members.append(packed[..., 0].T.detach().cpu().numpy())
    return (
        np.concatenate(chunks) * preprocessing['y_std'] + preprocessing['y_mean'],
        np.concatenate(members) * preprocessing['y_std'] + preprocessing['y_mean'],
    )


def verify(root, evidence):
    import torch

    config, selections, rows, hashes = load_evidence(root)
    parent_config, parent_rows, source = validate_parent(root, config)
    load_model_modules(source)
    torch.set_num_threads(4)
    preprocessing = torch.load(root / 'preprocessing.pt', map_location='cpu', weights_only=False)
    require(
        preprocessing['seed'] == parent_config['preprocessing_seed'] == 0,
        'Preprocessing seed differs',
    )
    canonical = {}
    for split in ('val', 'test'):
        x = np.load(root / 'data/california' / f'X_num_{split}.npy', allow_pickle=False)
        y = np.load(root / 'data/california' / f'Y_{split}.npy', allow_pickle=False).reshape(-1)
        transformed = np.nan_to_num(preprocessing['transformer'].transform(x)).astype(np.float32)
        canonical[split] = (
            torch.from_numpy(transformed[:, preprocessing['keep_features']].copy()),
            y,
        )
    checks = []
    for seed in SEEDS:
        parent_row = parent_rows[('relu', seed)]
        full_saved = torch.load(
            root / f'seed-{seed}/full/predictor.pt', map_location='cpu', weights_only=False
        )
        full_pack = full_saved['predictor'].eval().model_pack
        require(
            full_saved['selected_indices'] == parent_row['selected_indices']
            and full_saved['member_steps'] == parent_row['member_steps'],
            'Parent model identity differs',
        )
        parent_arrays = np.load(
            root / f'parent_evidence/relu/seed-{seed}/predictions.npz', allow_pickle=False
        )
        with parent_arrays:
            expected = check_selection(
                selections[seed], parent_arrays['member_pred_val'], parent_arrays['y_true_val']
            )
            require(
                expected['candidate_count'] == full_pack.n_models, 'Parent member count differs'
            )
            for size in SIZES:
                row = rows[(seed, size)]
                columns = expected['conditions'][size]
                require(
                    row['selected_columns'] == columns and row['n_members'] == len(columns),
                    'Wrong selected columns',
                )
                ids = [parent_row['selected_indices'][i] for i in columns]
                steps = [parent_row['member_steps'][i] for i in columns]
                require(
                    row['original_model_ids'] == ids and row['member_steps'] == steps,
                    'Selected identity differs',
                )
                require(
                    selections[seed]['condition_metadata'][size]
                    == {
                        'selected_columns': columns,
                        'original_model_ids': ids,
                        'member_steps': steps,
                    },
                    'Frozen checkpoint identity differs',
                )
                require(
                    row['validation_policy_selected']
                    == (size == expected['validation_policy_size_label']),
                    'Policy flag differs',
                )
                directory = root / row['artifact_dir']
                saved = torch.load(
                    directory / 'predictor.pt', map_location='cpu', weights_only=False
                )
                predictor = saved['predictor'].eval()
                require(
                    saved['selected_indices'] == ids and saved['member_steps'] == steps,
                    'Model metadata differs',
                )
                pack = predictor.model_pack
                require(pack.n_models == len(columns), 'Export did not shrink the model pack')
                require(
                    row['logical_parameters'] == pack.parameter_count(logical=True),
                    'Logical parameter count differs',
                )
                require(
                    row['physical_parameters'] == sum(p.numel() for p in pack.parameters()),
                    'Physical parameter count differs',
                )
                require(
                    row['serialized_bytes'] == (directory / 'predictor.pt').stat().st_size,
                    'Serialized size differs',
                )
                require(
                    row['unique_original_models'] == len(set(ids)), 'Unique model count differs'
                )
                require(
                    row['full_logical_parameters'] == full_pack.parameter_count(logical=True),
                    'Full logical parameters differ',
                )
                require(
                    row['full_physical_parameters']
                    == sum(p.numel() for p in full_pack.parameters()),
                    'Full physical parameters differ',
                )
                require(
                    row['full_serialized_bytes']
                    == (root / f'seed-{seed}/full/predictor.pt').stat().st_size,
                    'Full serialized size differs',
                )
                close(
                    row['logical_parameter_ratio'],
                    row['logical_parameters'] / row['full_logical_parameters'],
                    'Logical parameter ratio',
                )
                close(
                    row['physical_parameter_ratio'],
                    row['physical_parameters'] / row['full_physical_parameters'],
                    'Physical parameter ratio',
                )
                for target_index, original_column in enumerate(columns):
                    original = full_pack.export_member(original_column).state_dict()
                    reduced = pack.export_member(target_index).state_dict()
                    require(
                        original.keys() == reduced.keys()
                        and all(torch.equal(original[k], reduced[k]) for k in original),
                        'Exported checkpoint weights differ from the full parent',
                    )
                with np.load(directory / 'predictions.npz', allow_pickle=False) as arrays:
                    require(
                        set(arrays.files)
                        == {
                            f'{field}_{split}'
                            for field in ('y_true', 'y_pred', 'reference_pred')
                            for split in ('val', 'test')
                        },
                        'Prediction fields differ',
                    )
                    for split, (features, labels) in canonical.items():
                        check_canonical_labels(
                            labels, arrays[f'y_true_{split}'], parent_arrays[f'y_true_{split}']
                        )
                        member_predictions = np.asarray(
                            parent_arrays[f'member_pred_{split}'], dtype=np.float64
                        )
                        reference = member_predictions[:, columns].mean(axis=1)
                        full_reference = member_predictions.mean(axis=1)
                        close(
                            reference,
                            arrays[f'reference_pred_{split}'],
                            'Selected reference predictions',
                        )
                        close(rmse(labels, reference), row[f'rmse_{split}'], 'Recorded RMSE')
                        close(
                            rmse(labels, full_reference),
                            row[f'full_rmse_{split}'],
                            'Recorded full RMSE',
                        )
                        close(
                            row[f'original_parent_rmse_{split}'],
                            parent_row[f'rmse_{split}'],
                            'Original parent RMSE',
                        )
                        close(
                            full_reference,
                            parent_arrays[f'y_pred_{split}'],
                            'Original parent aggregation',
                            atol=1e-5,
                        )
                        replayed, replayed_members = replay(predictor, features, preprocessing)
                        close(replayed, arrays[f'y_pred_{split}'], 'Saved CPU replay', atol=1e-5)
                        close(
                            replayed,
                            reference,
                            'Exported predictor vs selected parent columns',
                            atol=1e-5,
                        )
                        close(
                            replayed_members,
                            member_predictions[:, columns],
                            'Exported individual checkpoints',
                            atol=1e-5,
                        )
                        saved_difference = float(
                            np.max(
                                np.abs(
                                    np.asarray(arrays[f'y_pred_{split}'], dtype=np.float64)
                                    - reference
                                )
                            )
                        )
                        close(
                            row[f'max_replay_difference_{split}'],
                            saved_difference,
                            'Recorded replay difference',
                        )
                        require(
                            0 <= row[f'max_replay_difference_member_{split}'] <= 1e-5,
                            'Recorded member replay exceeded tolerance',
                        )
                        close(
                            rmse(labels, arrays[f'y_pred_{split}']),
                            row[f'replay_rmse_{split}'],
                            'Saved replay RMSE',
                        )
                        max_difference = float(
                            np.max(np.abs(np.asarray(replayed, dtype=np.float64) - reference))
                        )
                        checks.append(
                            {
                                'selection_seed': seed,
                                'size_label': size,
                                'split': split,
                                'rows': len(labels),
                                'replay_max_abs_difference': max_difference,
                                'member_replay_max_abs_difference': float(
                                    np.max(
                                        np.abs(
                                            replayed_members.astype(np.float64)
                                            - member_predictions[:, columns]
                                        )
                                    )
                                ),
                            }
                        )
                close(
                    row['delta_test_rmse'],
                    row['rmse_test'] - row['full_rmse_test'],
                    'RMSE difference',
                )
                close(
                    row['relative_test_rmse_change'],
                    row['rmse_test'] / row['full_rmse_test'] - 1,
                    'Relative RMSE difference',
                )
    evidence.update(
        status='passed',
        fingerprint=fingerprint(config),
        completed_conditions=len(rows),
        split_prediction_arrays_checked=len(checks),
        manifest_files_checked=len(hashes),
        selection_seeds_checked=list(SEEDS),
        actual_model_weights_checked=True,
        prediction_atol=1e-5,
        predictions=checks,
        training_runs=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = args.output or root / 'verification-cpu.json'
    require(
        output.name.startswith('verification'),
        'Verification output must not overwrite study artifacts',
    )
    evidence = {
        'status': 'failed',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'device': 'cpu',
    }
    try:
        verify(root, evidence)
    except Exception as error:
        evidence['error'] = f'{type(error).__name__}: {error}'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    print(
        json.dumps(
            {
                key: evidence.get(key)
                for key in (
                    'status',
                    'completed_conditions',
                    'split_prediction_arrays_checked',
                    'error',
                )
            }
        )
    )
    return 0 if evidence['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
