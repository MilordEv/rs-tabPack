#!/usr/bin/env python3
"""Import the completed N=16/64 Higgs pair, verify CPU replay and report results.

The required SHA-256 must come from the trusted completed Colab job. Archived
Python and Torch pickle artifacts are executable: do not derive trust solely
from a checksum supplied alongside an unknown archive. No training is run.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import statistics
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = 'tabpack-higgs-additional-20261130-verified.zip'
HASH_MANIFEST = 'ARCHIVE_SHA256SUMS.json'
EXPECTED_GRID = {(n, seed) for n in (16, 64) for seed in (1, 2, 3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def safe_path(name):
    pure = PurePosixPath(name)
    canonical = pure.as_posix()
    require(
        name
        and not pure.is_absolute()
        and '..' not in pure.parts
        and '\\' not in name
        and ':' not in name
        and name.rstrip('/') == canonical
        and canonical != '.',
        f'Unsafe ZIP path: {name}',
    )
    return canonical


def validate_archive(path, expected_sha256):
    require(
        re.fullmatch(r'[0-9a-f]{64}', expected_sha256) is not None,
        'Expected SHA-256 must be 64 lowercase hexadecimal characters',
    )
    require(sha256(path) == expected_sha256, 'Archive SHA-256 differs from the trusted Colab value')
    with zipfile.ZipFile(path) as archive:
        entries, names, files = archive.infolist(), set(), set()
        for entry in entries:
            canonical = safe_path(entry.filename)
            require(canonical not in names, f'Duplicate ZIP path: {entry.filename}')
            names.add(canonical)
            require(not stat.S_ISLNK(entry.external_attr >> 16), f'ZIP symlink: {entry.filename}')
            if not entry.is_dir():
                files.add(entry.filename)
        require(archive.testzip() is None, 'ZIP CRC verification failed')
        require(HASH_MANIFEST in files, f'Missing {HASH_MANIFEST}')
        hashes = json.loads(archive.read(HASH_MANIFEST), object_pairs_hook=unique_object)
        require(
            isinstance(hashes, dict) and set(hashes) == files - {HASH_MANIFEST},
            'Archive checksum manifest must cover exactly all payload files',
        )
        for name, expected in hashes.items():
            safe_path(name)
            require(
                isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected),
                f'Invalid payload SHA-256: {name}',
            )
            with archive.open(name) as stream:
                require(
                    hashlib.file_digest(stream, 'sha256').hexdigest() == expected,
                    f'Payload SHA-256 differs: {name}',
                )
    return {'zip_entries': len(entries), 'zip_crc': 'passed', 'payload_files_checked': len(hashes)}


def verified_pair(root, verification, device):
    """Check the verifier's full matrix, not merely its passed flag."""
    require(
        verification['status'] == 'passed' and verification['smoke'] is False,
        'Verification is not a completed full run',
    )
    require(
        verification['device'] == device and verification['predictors_verified'] == 6,
        f'Expected six verified predictors on {device}',
    )
    rows = verification['predictions']
    grid = [(row['n_models'], row['evaluation_seed']) for row in rows]
    require(len(grid) == 6 and set(grid) == EXPECTED_GRID, 'Wrong or duplicate verification grid')
    require(
        verification['prediction_absolute_tolerance'] == 1e-5
        and verification['hp_prefix_pairing'] is True,
        'Unexpected tolerance or HP pairing',
    )
    require(
        len(verification['completed_attempts']) == 10
        and len(set(verification['completed_attempts'])) == 10,
        'Expected ten distinct completed attempts',
    )
    for row in rows:
        error = row['replay_max_abs_difference']
        require(
            row['rows'] == 19610 and math.isfinite(error) and 0 <= error <= 1e-5,
            'Incomplete test split or invalid replay difference',
        )
    configs = []
    for path in sorted((root / 'results/higgs-runs').glob('*/config.json')):
        config = read_json(path)
        if config['smoke'] is True:
            continue
        require(
            config['smoke'] is False
            and config['dataset'] == 'Higgs Small'
            and config['main_seed'] == 10
            and config['evaluation_seeds'] == [1, 2, 3]
            and config['n_models'] in (16, 64)
            and config['max_epochs'] is None
            and config['batch_size'] == 512
            and config['preprocessing_seed'] == 0,
            f'Configuration does not match bounded protocol: {path}',
        )
        require(
            config['device'] == 'cuda' and 'T4' in config.get('gpu', ''),
            'Full experiment was not run on the requested T4',
        )
        configs.append((path.parent, config))
    require(
        sorted(config['n_models'] for _, config in configs) == [16, 64],
        'Missing, duplicate or unexpected full configurations',
    )
    return sorted(configs, key=lambda item: item[1]['n_models'])


def selection_rows(config, summary, provenance, source):
    require(summary['status'] == 'complete' and summary['smoke'] is False, 'Incomplete summary')
    evaluation = summary['evaluation']
    require(sorted(row['seed'] for row in evaluation) == [1, 2, 3], 'Wrong evaluation seeds')
    values = [row['accuracy'] for row in evaluation]
    mean, sd = statistics.mean(values), statistics.pstdev(values)
    require(
        abs(mean - summary['mean_accuracy']) <= 1e-12
        and abs(sd - summary['std_accuracy_ddof0']) <= 1e-12,
        'Summary aggregation differs',
    )
    main = summary['main']
    retraining_seconds = sum(row['wall_seconds'] for row in evaluation)
    aggregate = {
        'provenance': provenance,
        'main_seed': config['main_seed'],
        'n_models': config['n_models'],
        'mean_accuracy': mean,
        'conditional_sd_ddof0': sd,
        'mean_log_loss': statistics.mean(row['log_loss'] for row in evaluation),
        'main_training_seconds': main['wall_seconds'],
        'retraining_seconds': retraining_seconds,
        'total_training_seconds': main['wall_seconds'] + retraining_seconds,
        'main_peak_allocated_mib': main['peak_cuda_allocated_mib'],
        'main_peak_reserved_mib': main['peak_cuda_reserved_mib'],
        'largest_retraining_peak_allocated_mib': max(
            row['peak_cuda_allocated_mib'] for row in evaluation
        ),
        'source': source,
    }
    individual = [
        {
            'provenance': provenance,
            'main_seed': config['main_seed'],
            'n_models': config['n_models'],
            'evaluation_seed': row['seed'],
            'accuracy': row['accuracy'],
            'log_loss': row['log_loss'],
            'training_seconds': row['wall_seconds'],
            'peak_allocated_mib': row['peak_cuda_allocated_mib'],
            'peak_reserved_mib': row['peak_cuda_reserved_mib'],
        }
        for row in evaluation
    ]
    return aggregate, individual


def historical_context():
    """Read the unchanged historical ZIP only after checking its recorded digest."""
    records = read_json(ROOT / 'results/archives/manifest.json')['archives']
    expected = next(row for row in records if row['file'] == 'higgs-t4-results.zip')
    path = ROOT / 'results/archives' / expected['file']
    if not path.exists():
        return (
            [],
            [],
            {
                'status': 'unavailable',
                'note': 'Historical ZIP absent; no historical numbers substituted',
            },
        )
    require(
        path.stat().st_size == expected['bytes'] and sha256(path) == expected['sha256'],
        'Historical Higgs ZIP differs from recorded SHA-256/size',
    )
    aggregates, evaluations, configs = [], [], []
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, 'Historical ZIP CRC failed')
        for name in sorted(archive.namelist()):
            if not name.endswith('/summary.json'):
                continue
            base = str(PurePosixPath(name).parent)
            config = json.loads(archive.read(base + '/config.json'))
            summary = json.loads(archive.read(name))
            require(
                config['main_seed'] == 0 and config['n_models'] in (16, 32, 64),
                'Unexpected historical cell',
            )
            aggregate, individual = selection_rows(config, summary, 'historical_main_seed_0', base)
            aggregates.append(aggregate)
            evaluations.extend(individual)
            configs.append(config)
    require(
        sorted(row['n_models'] for row in aggregates) == [16, 32, 64],
        'Incomplete historical context',
    )
    return (
        sorted(aggregates, key=lambda row: row['n_models']),
        evaluations,
        {
            'status': 'archive_integrity_verified',
            'archive': expected,
            'configs': configs,
            'note': 'Historical metrics were independently recomputed and CPU-replayed in reproducibility_20261130; this import rechecks ZIP integrity and summary aggregation.',
        },
    )


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_report(root, report, configs, cpu, gpu, archive_record):
    aggregates, evaluations = [], []
    for directory, config in configs:
        summary = read_json(directory / 'summary.json')
        aggregate, individual = selection_rows(
            config, summary, 'new_main_seed_10', str(directory.relative_to(root))
        )
        aggregates.append(aggregate)
        evaluations.extend(individual)
    # Accuracy is the primary paired effect. Retraining seed labels do not pair weights.
    lower, upper = aggregates
    effect = {
        'main_seed': 10,
        'mean_accuracy_n64_minus_n16': upper['mean_accuracy'] - lower['mean_accuracy'],
        'mean_accuracy_difference_percentage_points': 100
        * (upper['mean_accuracy'] - lower['mean_accuracy']),
        'main_time_ratio_n64_over_n16': upper['main_training_seconds']
        / lower['main_training_seconds'],
        'total_time_ratio_n64_over_n16': upper['total_training_seconds']
        / lower['total_training_seconds'],
        'main_memory_ratio_n64_over_n16': upper['main_peak_allocated_mib']
        / lower['main_peak_allocated_mib'],
    }
    historical, historical_evaluations, historical_evidence = historical_context()
    evidence = report / 'evidence'
    for directory, config in configs:
        target = evidence / f"n{config['n_models']}"
        target.mkdir()
        for name in ('config.json', 'summary.json'):
            shutil.copy2(directory / name, target / name)
    for name in (
        'SOURCE_SHA256SUMS.json',
        'environment.json',
        'pip-freeze.txt',
        'higgs-driver-status.json',
    ):
        shutil.copy2(root / name, evidence / name)
    shutil.copy2(root / 'higgs-verification-cuda.json', evidence / 'verification-cuda.json')
    analysis = {
        'new': aggregates,
        'paired_effect': effect,
        'historical_separate': historical,
        'historical_provenance': historical_evidence,
        'new_configs': [config for _, config in configs],
        'archive': archive_record,
        'cpu_verification': cpu,
        'gpu_verification': gpu,
    }
    save_json(report / 'analysis.json', analysis)
    write_csv(report / 'new_selections.csv', aggregates)
    write_csv(report / 'new_evaluations.csv', evaluations)
    if historical:
        write_csv(report / 'historical_separate.csv', historical)
        write_csv(report / 'historical_evaluations.csv', historical_evaluations)
    lines = [
        '# Дополнительный независимый отбор Higgs: N=16 против N=64',
        '',
        '**Новая пара полностью обучена и локально проверена.** Main seed 10; по три',
        'условных переобучения с seed 1/2/3. Архив сохранён без изменения байтов.',
        'Публикация архива пока ожидается; актуальный статус — в',
        '[метаданных](../../results/archives/higgs_additional_20261130.json).',
        '',
        '## Новые результаты — отдельно от исторических',
        '',
        '| N | Accuracy, среднее ± условное SD | Log loss, среднее | Отбор, с | Переобучения, с | Всего обучение, с | Main peak allocated / reserved, MiB |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in aggregates:
        lines.append(
            f"| {row['n_models']} | {row['mean_accuracy']:.6f} ± {row['conditional_sd_ddof0']:.6f} | {row['mean_log_loss']:.6f} | "
            f"{row['main_training_seconds']:.2f} | {row['retraining_seconds']:.2f} | {row['total_training_seconds']:.2f} | "
            f"{row['main_peak_allocated_mib']:.2f} / {row['main_peak_reserved_mib']:.2f} |"
        )
    lines += [
        '',
        f"Парная разность средних accuracy **N64 − N16 = {effect['mean_accuracy_n64_minus_n16']:+.9f}**",
        f"(**{effect['mean_accuracy_difference_percentage_points']:+.4f} п.п.**). Отношение времени отбора —",
        f"**{effect['main_time_ratio_n64_over_n16']:.3f}×**, полного обучения — **{effect['total_time_ratio_n64_over_n16']:.3f}×**,",
        f"пиковой выделенной памяти основного этапа — **{effect['main_memory_ratio_n64_over_n16']:.3f}×**.",
        '',
        '| N | Evaluation seed | Accuracy | Log loss | Время, с | Peak allocated, MiB |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in evaluations:
        lines.append(
            f"| {row['n_models']} | {row['evaluation_seed']} | {row['accuracy']:.9f} | {row['log_loss']:.9f} | "
            f"{row['training_seconds']:.2f} | {row['peak_allocated_mib']:.2f} |"
        )
    lines += ['', '## Историческая серия main seed 0 — контекст', '']
    if historical:
        lines += [
            '| N | Accuracy, среднее ± условное SD | Main training, с | Total training, с |',
            '|---:|---:|---:|---:|',
        ]
        for row in historical:
            lines.append(
                f"| {row['n_models']} | {row['mean_accuracy']:.6f} ± {row['conditional_sd_ddof0']:.6f} | "
                f"{row['main_training_seconds']:.2f} | {row['total_training_seconds']:.2f} |"
            )
        old = {row['n_models']: row for row in historical}
        old_effect = old[64]['mean_accuracy'] - old[16]['mean_accuracy']
        lines += [
            '',
            f'Историческая разность N64 − N16: **{old_effect:+.9f}**. Новые и исторические',
            'строки не объединены в общие mean/SD: source fingerprint изменён, подробности',
            'окружений и исходников сохранены в `analysis.json`. Эта пара добавляет один',
            'полный отбор на размер, а не три независимых отбора.',
        ]
    else:
        lines += ['Исторический ZIP отсутствует; значения из документации не подставлялись.']
    largest = max(row['replay_max_abs_difference'] for row in cpu['predictions'])
    lines += [
        '',
        '## Проверка и ограничения',
        '',
        '- Проверены trusted SHA-256 архива, CRC, безопасные пути и полное покрытие payload hashes.',
        '- Исходники и данные совпали по 33 отдельным SHA с подготовленным frozen input.',
        '- GPU и независимый архивный CPU verifier проверили шесть predictors, canonical test',
        '  из 19 610 строк, все completion manifests и вложенность HP-пулов N16/N64.',
        f'- Максимальная разность CPU вероятностей: **{largest:.9g}**, фиксированный допуск `1e-5`.',
        '- Отбор и early stopping используют validation; test уже просматривался в проекте.',
        '- SD характеризует три переобучения после одного отбора. Оно не измеряет неопределённость',
        '  между независимыми отборами и не доказывает статистическую значимость эффекта.',
        '- Один T4, последовательный фиксированный порядок N16 → N64. Время включает только',
        '  train call с синхронизацией; исключает preprocessing, export, inference и файловые операции.',
        '- Peak allocated/reserved — показатели аллокатора CUDA, не общая память GPU.',
        '- Совпадение начального HP-префикса не означает одинаковые начальные веса или траектории RNG.',
        '- Точный исходный архив сохранён; новые CPU evidence и отчёт находятся отдельно от него.',
        '',
    ]
    (report / 'report.md').write_text('\n'.join(lines))
    return effect


def import_archive(args):
    archive, output, report = (
        args.archive.resolve(),
        args.output.resolve(),
        args.report_dir.resolve(),
    )
    expected = args.sha256.lower()
    metadata_path = ROOT / 'results/archives/higgs_additional_20261130.json'
    preserved = ROOT / 'results/archives' / ARCHIVE_NAME
    require(not output.exists(), f'Extraction directory exists; choose a new --output: {output}')
    require(not report.exists(), f'Report directory exists; choose a new --report-dir: {report}')
    require(
        not output.is_relative_to(report) and not report.is_relative_to(output),
        'Extraction and report directories must be separate',
    )
    require(
        not metadata_path.exists(), f'Metadata exists; review before re-import: {metadata_path}'
    )
    checks = validate_archive(archive, expected)
    if preserved.exists():
        require(
            sha256(preserved) == expected,
            'Existing preserved archive differs; refusing to overwrite',
        )
    else:
        preserved.parent.mkdir(parents=True, exist_ok=True)
        with archive.open('rb') as source, preserved.open('xb') as target:
            shutil.copyfileobj(source, target)
    require(sha256(preserved) == expected, 'Preserved copy checksum failed')
    metadata = {
        'archive': ARCHIVE_NAME,
        'bytes': preserved.stat().st_size,
        'sha256': expected,
        **checks,
        'imported_utc': datetime.now(timezone.utc).isoformat(),
        'extracted_root': str(output),
        'report': str(report / 'report.md'),
        'status': 'archive_verified',
        'publication': {'status': 'pending'},
        'pending': ['CPU replay', 'report', 'GitHub publication and server digest verification'],
    }
    save_json(metadata_path, metadata)
    try:
        output.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(preserved) as bundle:
            bundle.extractall(output)
        source_reference = read_json(ROOT / 'results/archives/higgs_additional_input_20261130.json')
        frozen = read_json(output / 'SOURCE_SHA256SUMS.json')
        require(
            frozen == source_reference['source_sha256'] and len(frozen) == 33,
            'Archived inputs differ from the frozen 33-file source/data reference',
        )
        for name, expected_source in frozen.items():
            safe_path(name)
            require(sha256(output / name) == expected_source, f'Frozen input differs: {name}')
        driver = read_json(output / 'higgs-driver-status.json')
        require(driver['status'] == 'verified', 'Driver did not finish full verification')
        require(
            [stage['name'] for stage in driver['completed_stages']]
            == ['smoke', 'smoke-verification', 'full-n16', 'full-n64', 'full-verification'],
            'Driver did not complete the requested full stages',
        )
        gpu = read_json(output / 'higgs-verification-cuda.json')
        configs = verified_pair(output, gpu, 'cuda')
        require(
            gpu['frozen_input_files_checked'] == 33, 'GPU verifier did not check all frozen inputs'
        )
        report.mkdir(parents=True, exist_ok=False)
        evidence = report / 'evidence'
        evidence.mkdir()
        verification = evidence / 'verification-cpu.json'
        command = [
            sys.executable,
            str(output / 'scripts/verify_higgs_additional.py'),
            '--device',
            'cpu',
            '--output',
            str(verification),
        ]
        with (evidence / 'cpu-replay.log').open('w') as log:
            subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)
        cpu = read_json(verification)
        verified_pair(output, cpu, 'cpu')
        require(
            cpu['frozen_input_files_checked'] == 33, 'CPU verifier did not check all frozen inputs'
        )
        metadata.update(
            verification_cpu=cpu,
            source_manifest_sha256=sha256(output / 'SOURCE_SHA256SUMS.json'),
            frozen_input_files=33,
            cpu_command=command,
            pending=['report', 'GitHub publication and server digest verification'],
        )
        save_json(metadata_path, metadata)
        effect = build_report(
            output,
            report,
            configs,
            cpu,
            gpu,
            {'file': ARCHIVE_NAME, 'sha256': expected, 'bytes': preserved.stat().st_size},
        )
        metadata.update(
            status='locally_verified',
            paired_effect=effect,
            pending=['GitHub publication and server digest verification'],
        )
    except Exception as error:
        metadata.update(status='failed', error=f'{type(error).__name__}: {error}')
        save_json(metadata_path, metadata)
        raise
    save_json(metadata_path, metadata)
    print(
        json.dumps(
            {
                'status': metadata['status'],
                'archive': str(preserved),
                'report': str(report / 'report.md'),
                'publication': 'pending',
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument(
        '--sha256', required=True, help='SHA-256 printed by the trusted completed Colab job'
    )
    parser.add_argument(
        '--output', type=Path, default=ROOT / 'results/higgs-additional/imported-20261130'
    )
    parser.add_argument(
        '--report-dir', type=Path, default=ROOT / 'reports/higgs_additional_20261130'
    )
    import_archive(parser.parse_args())


if __name__ == '__main__':
    main()
