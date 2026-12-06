#!/usr/bin/env python3
"""Rebuild the historical main-study tables from preserved ZIPs, without training.

Works outside the repository: only this script, archive metadata and ZIPs are
needed. No current project modules are imported. Optional Higgs inference uses
the pinned vendor source and data from the verified preservation bundle.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

BUNDLE = 'tabpack-verified-local-20261116-complete-architecture.zip'
CALIFORNIA = 'tabpack-t4-complete.zip'
HIGGS = 'higgs-t4-results.zip'
PREDICTION_TOLERANCE = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(archive, name):
    return json.loads(archive.read(name))


def close(actual, expected, name, tolerance=1e-12):
    require(
        np.isfinite(actual) and abs(actual - expected) <= tolerance,
        f'{name}: recomputed {actual}, recorded {expected}, tolerance {tolerance}',
    )


def safe_name(name):
    p = PurePosixPath(name)
    require(
        not p.is_absolute() and '..' not in p.parts and '\\' not in name,
        f'Unsafe archive path: {name}',
    )
    require(bool(p.parts) and ':' not in p.parts[0], f'Unsafe archive path: {name}')
    return p


def check_archive(path, expected):
    require(path.stat().st_size == expected['bytes'], f'Archive size: {path.name}')
    actual = file_digest(path)
    require(actual == expected['sha256'], f'Archive SHA-256: {path.name}')
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), f'Duplicate ZIP names: {path.name}')
        for info in archive.infolist():
            safe_name(info.filename)
            require(not stat.S_ISLNK(info.external_attr >> 16), f'ZIP symlink: {info.filename}')
        require(archive.testzip() is None, f'ZIP CRC failure: {path.name}')
        hashes_checked = 0
        for manifest in ('MANIFEST.sha256', 'ARCHIVE_SHA256SUMS'):
            if manifest not in names:
                continue
            listed = {}
            for line in archive.read(manifest).decode().splitlines():
                if not line.strip():
                    continue
                expected_hash, name = line.split(maxsplit=1)
                name = name.lstrip('*')
                safe_name(name)
                require(name not in listed, f'Duplicate manifest path: {name}')
                require(digest(archive.read(name)) == expected_hash, f'Payload hash: {name}')
                listed[name] = expected_hash
            payload = {info.filename for info in archive.infolist() if not info.is_dir()}
            require(set(listed) == payload - {manifest}, f'Incomplete hash coverage: {path.name}')
            hashes_checked += len(listed)
    return {
        'file': path.name,
        'bytes': path.stat().st_size,
        'sha256': actual,
        'zip_entries': len(names),
        'payload_hashes_checked': hashes_checked,
        'sha256_crc_and_paths': 'passed',
    }


def verify_bundle(bundle):
    """Verify canonical data files and upstream Git blob identities independently."""
    checks = []
    for dataset in ('california', 'higgs'):
        source = read_json(bundle, f'data/{dataset}/SOURCE.json')
        for item in source['files']:
            name = f"data/{dataset}/{PurePosixPath(item['path']).name}"
            raw = bundle.read(name)
            require(len(raw) == item['size'] and digest(raw) == item['sha256'], name)
            checks.append(name)
    vendor = read_json(bundle, 'vendor/SOURCE.json')
    for item in vendor['files']:
        name = 'vendor/tabpack/' + item['path']
        raw = bundle.read(name)
        blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
        require(len(raw) == item['bytes'] and blob == item['git_blob_sha1'], name)
        checks.append(name)
    return {'files_checked': checks, 'upstream_commit': vendor['commit']}


def load_array(archive, name):
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def california_rows(archive, canonical_y):
    selections, evaluations = [], []
    summaries = sorted(n for n in archive.namelist() if n.endswith('/summary.json'))
    require(len(summaries) == 7, 'Expected seven historical California selections')
    for name in summaries:
        base = str(PurePosixPath(name).parent)
        summary = read_json(archive, name)
        config = read_json(archive, base + '/config.json')
        main = read_json(archive, base + '/main.json')
        require(summary['full_experiment_completed'] and not config['quick_test'], base)
        require(digest(archive.read(base + '/selected.pt')) == main['selected_sha256'], base)
        values = []
        for saved in summary['test_rmse_by_seed']:
            prefix = f"{base}/seed-{saved['seed']}"
            result = read_json(archive, prefix + '/result.json')
            with load_array(archive, prefix + '/test_predictions.npz') as prediction:
                y, yhat = prediction['y_true'], prediction['y_pred']
                require(np.array_equal(y, canonical_y), 'California canonical test labels')
                require(yhat.shape == y.shape and np.isfinite(yhat).all(), prefix)
                value = float(np.sqrt(np.mean((yhat.astype(np.float64) - y) ** 2)))
            close(value, saved['test_rmse'], prefix)
            close(value, result['test_rmse'], prefix)
            values.append(value)
            evaluations.append(
                {
                    'dataset': 'California',
                    'n_models': config['n_models'],
                    'main_seed': config['main_seed'],
                    'evaluation_seed': saved['seed'],
                    'metric': 'RMSE',
                    'value': value,
                    'training_seconds': result['wall_seconds'],
                    'source': prefix,
                }
            )
        require(len(values) == 3 and config['evaluation_seeds'] == [1, 2, 3], base)
        close(float(np.mean(values)), summary['test_rmse_mean'], base + ' mean')
        close(float(np.std(values)), summary['test_rmse_std_ddof0'], base + ' SD')
        selections.append(selection_row('California', 'RMSE', config, main, values, base))
    return selections, evaluations


def selection_row(dataset, metric, config, main, values, source):
    return {
        'dataset': dataset,
        'n_models': config['n_models'],
        'main_seed': config['main_seed'],
        'metric': metric,
        'mean': float(np.mean(values)),
        'conditional_sd_ddof0': float(np.std(values)),
        'evaluation_count': len(values),
        'main_training_seconds': main['wall_seconds'],
        'main_peak_allocated_mib': main['peak_cuda_allocated_mib'],
        'source': source,
    }


def higgs_rows(archive, canonical_y):
    selections, evaluations, replay_inputs = [], [], []
    manifests = 0
    files_checked = 0
    largest_log_loss_difference = 0.0
    summaries = sorted(n for n in archive.namelist() if n.endswith('/summary.json'))
    require(len(summaries) == 3, 'Expected three historical Higgs selections')
    for name in summaries:
        base = str(PurePosixPath(name).parent)
        summary = read_json(archive, name)
        config = read_json(archive, base + '/config.json')
        require(summary['status'] == 'complete' and not config['smoke'], base)
        selection_hash = digest(archive.read(base + '/main/attempt-0001/selection.pt'))
        for member in archive.namelist():
            if not member.startswith(base + '/') or not member.endswith('/complete.json'):
                continue
            marker = read_json(archive, member)
            require(marker['fingerprint'] == summary['fingerprint'], member)
            parent = PurePosixPath(member).parent
            for filename, expected in marker['files'].items():
                safe_name(filename)
                require(digest(archive.read(str(parent / filename))) == expected, member + filename)
                files_checked += 1
            if 'selection_sha256' in marker:
                require(marker['selection_sha256'] == selection_hash, member)
            manifests += 1
        values = []
        for saved in summary['evaluation']:
            prefix = f"{base}/seed-{saved['seed']}/attempt-0001"
            result = read_json(archive, prefix + '/result.json')
            with load_array(archive, prefix + '/test_predictions.npz') as prediction:
                y, proba = prediction['y_true'], prediction['probabilities']
                require(np.array_equal(y, canonical_y), 'Higgs canonical test labels')
                require(proba.shape == (len(y), 2) and np.isfinite(proba).all(), prefix)
                require((proba >= 0).all() and (proba <= 1).all(), prefix + ' probability bounds')
                require(
                    np.allclose(proba.sum(1), 1, rtol=0, atol=1e-5), prefix + ' probability sums'
                )
                value = float(np.mean(proba.argmax(-1) == y))
                loss = float(-np.log(np.clip(proba[np.arange(len(y)), y], 1e-15, 1)).mean())
                tolerance = 1e-7 if proba.dtype == np.float32 else 1e-12
            close(value, saved['accuracy'], prefix)
            close(value, result['accuracy'], prefix)
            close(loss, saved['log_loss'], prefix + ' log loss', tolerance)
            close(loss, result['log_loss'], prefix + ' log loss', tolerance)
            largest_log_loss_difference = max(
                largest_log_loss_difference, abs(loss - saved['log_loss'])
            )
            values.append(value)
            evaluations.append(
                {
                    'dataset': 'Higgs',
                    'n_models': config['n_models'],
                    'main_seed': config['main_seed'],
                    'evaluation_seed': saved['seed'],
                    'metric': 'accuracy',
                    'value': value,
                    'training_seconds': result['wall_seconds'],
                    'source': prefix,
                }
            )
            replay_inputs.append(
                {
                    'prefix': prefix,
                    'preprocessing': base + '/common/attempt-0001/preprocessing.pt',
                    'n_models': config['n_models'],
                    'evaluation_seed': saved['seed'],
                }
            )
        require(len(values) == 3 and config['evaluation_seeds'] == [1, 2, 3], base)
        close(float(np.mean(values)), summary['mean_accuracy'], base + ' mean')
        close(float(np.std(values)), summary['std_accuracy_ddof0'], base + ' SD')
        selections.append(selection_row('Higgs', 'accuracy', config, summary['main'], values, base))
    require(manifests == 15, 'Expected 15 Higgs completion manifests')
    return (
        selections,
        evaluations,
        replay_inputs,
        {
            'completion_manifests_checked': manifests,
            'manifest_files_checked': files_checked,
            'max_log_loss_difference': largest_log_loss_difference,
        },
    )


def replay_higgs(archive, bundle, replay_inputs):
    """Load only integrity-verified project artifacts; never fit or train anything."""
    import torch
    import sklearn

    torch.set_num_threads(4)
    require('tabpackage' not in sys.modules, 'Run as a fresh process for isolated vendor imports')
    evidence = {
        'status': 'passed',
        'torch': torch.__version__,
        'sklearn': sklearn.__version__,
        'device': 'cpu',
        'prediction_tolerance': PREDICTION_TOLERANCE,
        'models': [],
    }
    with tempfile.TemporaryDirectory(prefix='tabpack-higgs-replay-') as work:
        root = Path(work).resolve()
        for member in bundle.namelist():
            if member.startswith('vendor/tabpack/') and not member.endswith('/'):
                target = root / safe_name(member)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.read(member))
        sys.path.insert(0, str(root / 'vendor/tabpack/src'))
        import tabpackage

        require(Path(tabpackage.__file__).resolve().is_relative_to(root), 'Wrong vendor import')
        raw_x = load_array(bundle, 'data/higgs/X_num_test.npy')
        for item in replay_inputs:
            # Whole-object Torch files are trusted only after outer/archive/manifest checks.
            preprocessing = torch.load(
                io.BytesIO(archive.read(item['preprocessing'])),
                map_location='cpu',
                weights_only=False,
            )
            features = np.nan_to_num(preprocessing['transformer'].transform(raw_x)).astype(
                np.float32
            )
            features = torch.from_numpy(features[:, preprocessing['keep_features']].copy())
            model = torch.load(
                io.BytesIO(archive.read(item['prefix'] + '/predictor.pt')),
                map_location='cpu',
                weights_only=False,
            ).eval()
            batches = []
            with torch.inference_mode():
                for batch in features.split(512):
                    _, ensemble = model(batch, None)
                    batches.append(ensemble['greedy'].numpy())
            replayed = np.concatenate(batches)
            with load_array(archive, item['prefix'] + '/test_predictions.npz') as saved:
                recorded, y = saved['probabilities'], saved['y_true']
                difference = float(np.max(np.abs(recorded - replayed)))
                require(
                    difference <= PREDICTION_TOLERANCE, 'Higgs replay tolerance: ' + item['prefix']
                )
                changed_labels = int(np.sum(recorded.argmax(1) != replayed.argmax(1)))
                replay_accuracy = float(np.mean(replayed.argmax(1) == y))
            evidence['models'].append(
                {
                    **item,
                    'max_probability_difference': difference,
                    'changed_argmax_labels': changed_labels,
                    'replayed_accuracy': replay_accuracy,
                    'rows': len(y),
                }
            )
            print('Replayed', item['n_models'], item['evaluation_seed'], difference, flush=True)
            del model
    return evidence


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_text(audit, rows):
    lines = [
        '# Проверка воспроизводимости основной части',
        '',
        'Проверка выполнена без нового обучения. Таблицы заново рассчитаны из ZIP,',
        'без чтения прежних отчётов или импорта текущих модулей проекта.',
        '',
        '## Результаты',
        '',
        '| Датасет | Кандидаты | Seed отбора | Метрика | Среднее ± условное SD | Время отбора, с | Peak allocated, MiB |',
        '|---|---:|---:|---|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['n_models']} | {row['main_seed']} | {row['metric']} | "
            f"{row['mean']:.6f} ± {row['conditional_sd_ddof0']:.6f} | "
            f"{row['main_training_seconds']:.2f} | {row['main_peak_allocated_mib']:.2f} |"
        )
    lines += [
        '',
        'SD рассчитано по трём переобучениям после одного отбора. Это не разброс',
        'между независимыми отборами. Время и память — только основной этап отбора.',
        '',
        '## Проверенные границы',
        '',
        f"- SHA-256, размер, CRC и безопасные пути проверены для {len(audit['archives'])} архивов.",
        '- Пересчитаны 21 RMSE California и 9 accuracy / log loss Higgs; проверены все 10 средних и SD.',
        '- Test labels совпали с canonical split из отдельно проверенного preservation bundle.',
        '- Проверены семь SHA выбранных California конфигураций и 15 Higgs completion manifests.',
        '- Проверены hashes canonical data и Git blob identities pinned upstream runtime.',
        '- Сведения о времени и памяти перенесены из сохранённых записей; измерения заново не выполнялись.',
        '',
    ]
    replay = audit['higgs_replay']
    if replay['status'] == 'passed':
        largest = max(x['max_probability_difference'] for x in replay['models'])
        changed = sum(x['changed_argmax_labels'] for x in replay['models'])
        lines += [
            f"Higgs CPU replay: **{len(replay['models'])}/9 predictors passed**, максимальное",
            f'расхождение вероятностей **{largest:.9g}** при допуске `1e-5`;',
            f'изменённых argmax-ответов: **{changed}**. Использованы сохранённые preprocessing,',
            'веса, canonical test data и точный pinned vendor из архивов, в отдельном временном каталоге.',
            '',
        ]
    else:
        lines += [
            'Higgs CPU replay не запрашивался; проверены сохранённые вероятности и manifests.',
            '',
        ]
    lines += [
        '## Что эта проверка не устанавливает',
        '',
        '- California: отсутствуют predictor weights, completion manifests и точный исторический',
        '  `run_multiseed.py`. Возможен пересчёт метрик, но не inference replay или точное повторение обучения.',
        '- Higgs: inference replay не восстанавливает исторический training runner и не является переобучением.',
        '- Команда аудита не устанавливает зависимости; подготовка окружения документируется отдельно.',
        '- Полный исходный data.tar не скачивался: проверены конкретные canonical файлы, не весь upstream архив.',
        '- Дополнительные новые отборы Higgs, если они идут параллельно, в эту историческую таблицу не входят.',
        '',
        '## Одна команда',
        '',
        '```sh',
        'python scripts/audit_main_archives.py --archives-dir results/archives \\',
        '  --output reports/reproducibility_20261130 --replay-higgs',
        '```',
        '',
        'Нужны NumPy 2.2.6; для CPU replay также PyTorch 2.7.1, scikit-learn 1.6.1',
        'и зависимости pinned tabpackage. Скрипт не требует результатов, распакованных в рабочую копию.',
        'Для проверки из произвольного каталога передайте абсолютные пути к скрипту, архивам и output.',
        '',
        'Машиночитаемые результаты: `audit.json`, `main_results.csv`, `per_evaluation.csv`.',
        '',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay-higgs', action='store_true')
    args = parser.parse_args()
    metadata = json.loads((args.archives_dir / 'manifest.json').read_text())['archives']
    for name in ('comparison', 'activation', 'compression', 'width'):
        record = json.loads((args.archives_dir / f'{name}_20261129.json').read_text())
        metadata.append(
            {'file': record['archive'], 'bytes': record['bytes'], 'sha256': record['sha256']}
        )
    archive_checks = [
        check_archive(args.archives_dir / record['file'], record) for record in metadata
    ]
    with (
        zipfile.ZipFile(args.archives_dir / BUNDLE) as bundle,
        zipfile.ZipFile(args.archives_dir / CALIFORNIA) as california,
        zipfile.ZipFile(args.archives_dir / HIGGS) as higgs,
    ):
        data_checks = verify_bundle(bundle)
        california_y = load_array(bundle, 'data/california/Y_test.npy')
        higgs_y = load_array(bundle, 'data/higgs/Y_test.npy')
        cal_rows, cal_eval = california_rows(california, california_y)
        hg_rows, hg_eval, replay_inputs, hg_checks = higgs_rows(higgs, higgs_y)
        replay = (
            replay_higgs(higgs, bundle, replay_inputs)
            if args.replay_higgs
            else {'status': 'not_requested'}
        )
    rows = sorted(cal_rows + hg_rows, key=lambda r: (r['dataset'], r['main_seed'], r['n_models']))
    evaluations = sorted(
        cal_eval + hg_eval,
        key=lambda r: (r['dataset'], r['main_seed'], r['n_models'], r['evaluation_seed']),
    )
    audit = {
        'status': 'passed',
        'python': platform.python_version(),
        'numpy': np.__version__,
        'script_sha256': file_digest(Path(__file__)),
        'archives': archive_checks,
        'canonical_data_and_vendor': data_checks,
        'higgs_checks': hg_checks,
        'california_evaluations_checked': len(cal_eval),
        'higgs_evaluations_checked': len(hg_eval),
        'higgs_replay': replay,
        'main_results': rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
    write_csv(args.output / 'main_results.csv', rows)
    write_csv(args.output / 'per_evaluation.csv', evaluations)
    (args.output / 'report.md').write_text(report_text(audit, rows))
    print(
        json.dumps(
            {
                'status': 'passed',
                'archives': len(archive_checks),
                'california_evaluations': len(cal_eval),
                'higgs_evaluations': len(hg_eval),
                'higgs_replay': replay['status'],
            }
        )
    )


if __name__ == '__main__':
    main()
