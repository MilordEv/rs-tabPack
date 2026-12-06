#!/usr/bin/env python3
"""Run one Higgs selection and repeated evaluations, saving verifiable artifacts."""
import argparse
import copy
import contextlib
import traceback
import hashlib
import json
import platform
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src'), str(ROOT / 'scripts')]
import numpy as np
import sklearn
import torch

from higgs_experiment import load_data, preprocess, train, predict
from seminar_tabpack import sample_hyperparameters
from run_colab_reproduction import (
    check_muon,
    muon_fp32,
    explicit_bf16_unsupported,
    save_json,
    save_torch,
    Tee,
)
import tabpackage.optim


def check_device(device):
    """Use the upstream Muon BF16 path, falling back to FP32 on MPS if needed."""
    if device.type != "mps":
        return check_muon(device)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    gradient = torch.randn(2, 384, 384, device=device)
    try:
        value = tabpackage.optim._zeropower_via_newtonschulz5(gradient, 5)
        torch.mps.synchronize()
        if not torch.isfinite(value).all().item():
            raise ArithmeticError("Non-finite BF16 Muon probe")
    except (RuntimeError, NotImplementedError) as error:
        if not explicit_bf16_unsupported(error):
            raise
        # Record the complete reason; validate the FP32 path before switching.
        value = muon_fp32(gradient, 5)
        torch.mps.synchronize()
        if not torch.isfinite(value).all().item():
            raise ArithmeticError("Non-finite FP32 Muon probe")
        tabpackage.optim._zeropower_via_newtonschulz5 = muon_fp32
        return {
            "effective_dtype": "float32",
            "adapted": True,
            "probe": "mps_fp32_control_passed",
            "original_error": str(error),
        }
    return {"effective_dtype": "bfloat16", "adapted": False, "probe": "mps_bf16_passed"}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def begin_measurement(device):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def measurement(device, start):
    sync(device)
    return {
        "wall_seconds": time.perf_counter() - start,
        "peak_cuda_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
        ),
        "peak_cuda_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None
        ),
        "mps_peak_memory": None,
    }


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    upstream = json.loads((ROOT / 'vendor/SOURCE.json').read_text())
    for item in upstream['files']:
        contents = (ROOT / 'vendor/tabpack' / item['path']).read_bytes()
        blob = b'blob ' + str(len(contents)).encode() + b'\0' + contents
        if (
            len(contents) != item['bytes']
            or hashlib.sha1(blob).hexdigest() != item['git_blob_sha1']
        ):
            raise ValueError(f"Upstream source mismatch: {item['path']}")
    compatibility = check_device(device)
    raw, source = load_data(ROOT)
    indices = None
    if args.smoke:
        indices = {}
        for split, size in [('train', 256), ('val', 128), ('test', 128)]:
            ids = np.random.default_rng(0).permutation(len(raw[split]['y']))[:size]
            indices[split] = ids.tolist()
            raw[split] = {key: value[ids] for key, value in raw[split].items()}
    data, preprocessing = preprocess(raw)
    files = [
        'src/higgs_experiment.py',
        'src/seminar_tabpack.py',
        'scripts/run_higgs.py',
        'scripts/run_colab_reproduction.py',
        'data/higgs/SOURCE.json',
    ]
    config = {
        'dataset': 'Higgs Small',
        'smoke': args.smoke,
        'n_models': args.n_models,
        'main_seed': args.main_seed,
        'evaluation_seeds': args.seeds,
        'max_epochs': 1 if args.smoke else None,
        'batch_size': 512,
        'preprocessing_seed': 0,
        'data_revision': source['hf_revision'],
        'upstream_commit': json.loads((ROOT / 'vendor/SOURCE.json').read_text())['commit'],
        'source_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'sklearn': sklearn.__version__,
        'device': str(device),
        'mps_fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'muon': compatibility,
        'threads': args.threads,
        'training_boundary': 'train call only; device sync before and after; excludes preprocessing, predictor export, inference and file I/O',
        'memory_boundary': 'CUDA allocator peaks during the same train call; MPS peak not measured',
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    output = ROOT / 'results' / 'higgs-runs' / fingerprint
    if output.exists():
        if not (output / 'config.json').is_file():
            raise ValueError('Existing run has no complete config; refusing to overwrite it')
        if json.loads((output / 'config.json').read_text()) != config:
            raise ValueError('Existing run has a different configuration or fingerprint')
    else:
        output.mkdir(parents=True)
        save_json(output / 'config.json', config)
    with (output / 'run.log').open('a', encoding='utf-8', buffering=1) as log:
        with (
            contextlib.redirect_stdout(Tee(sys.stdout, log)),
            contextlib.redirect_stderr(Tee(sys.stderr, log)),
        ):
            print(f'\nStarting or resuming run {fingerprint}', flush=True)
            try:
                execute_run(
                    output, fingerprint, config, args, data, raw, preprocessing, indices, device
                )
            except BaseException:
                traceback.print_exc()
                raise


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_attempt(parent):
    """Never reuse an incomplete attempt, so interruptions cannot erase evidence."""
    parent.mkdir(exist_ok=True)
    for number in range(1, 10000):
        attempt = parent / f'attempt-{number:04d}'
        try:
            attempt.mkdir()
            return attempt
        except FileExistsError:
            continue
    raise RuntimeError('Too many attempts')


def completed_attempt(parent, fingerprint, selection_sha=None):
    attempts = sorted(parent.glob('attempt-*/complete.json')) if parent.exists() else []
    if len(attempts) > 1:
        raise ValueError(f'Multiple completed attempts: {parent}')
    if not attempts:
        return None, None
    marker = json.loads(attempts[0].read_text())
    if marker['fingerprint'] != fingerprint:
        raise ValueError('Completed attempt has a different fingerprint')
    if selection_sha is not None and marker.get('selection_sha256') != selection_sha:
        raise ValueError('Evaluation was produced from a different main selection')
    directory = attempts[0].parent
    for name, digest in marker['files'].items():
        if sha256(directory / name) != digest:
            raise ValueError(f'Completed artifact changed: {directory / name}')
    return directory, marker


def mark_complete(directory, fingerprint, names, selection_sha=None):
    marker = {
        'fingerprint': fingerprint,
        'files': {name: sha256(directory / name) for name in names},
    }
    if selection_sha is not None:
        marker['selection_sha256'] = selection_sha
    save_json(directory / 'complete.json', marker)


def validate_evaluation(directory, seed, y):
    row = json.loads((directory / 'result.json').read_text())
    if row['seed'] != seed:
        raise ValueError('Wrong evaluation seed')
    with np.load(directory / 'test_predictions.npz', allow_pickle=False) as saved:
        if not np.array_equal(saved['y_true'], y):
            raise ValueError('Saved test labels differ from the current split')
        proba = saved['probabilities']
        if proba.shape != (len(y), 2) or not np.isfinite(proba).all():
            raise ValueError('Invalid saved probabilities')
        accuracy = float(np.mean(proba.argmax(-1) == y))
        log_loss = float(-np.log(np.clip(proba[np.arange(len(y)), y], 1e-15, 1)).mean())
        if not np.isclose(row['accuracy'], accuracy, rtol=0, atol=1e-12):
            raise ValueError('Saved accuracy does not match predictions')
        # Float32 reductions can differ by one rounding step across platforms.
        loss_tolerance = 1e-7 if proba.dtype == np.float32 else 1e-12
        if not np.isclose(row['log_loss'], log_loss, rtol=0, atol=loss_tolerance):
            raise ValueError('Saved log loss does not match predictions')
    return row


def execute_run(output, fingerprint, config, args, data, raw, preprocessing, indices, device):
    # Common artifacts are created once. Their checksums are bound to the run.
    common = output / 'common'
    directory, _ = completed_attempt(common, fingerprint)
    if directory is None:
        directory = new_attempt(common)
        save_torch(directory / 'preprocessing.pt', preprocessing)
        save_json(
            directory / 'initial_hyperparameters.json',
            sample_hyperparameters(args.n_models, args.main_seed),
        )
        save_json(directory / 'subset_indices.json', indices)
        mark_complete(
            directory,
            fingerprint,
            ['preprocessing.pt', 'initial_hyperparameters.json', 'subset_indices.json'],
        )
    initial = json.loads((directory / 'initial_hyperparameters.json').read_text())
    if initial != sample_hyperparameters(args.n_models, args.main_seed):
        raise ValueError('Saved initial hyperparameters differ')
    if json.loads((directory / 'subset_indices.json').read_text()) != indices:
        raise ValueError('Saved subset differs')

    main_dir, _ = completed_attempt(output / 'main', fingerprint)
    if main_dir is None:
        main_dir = new_attempt(output / 'main')
        print(f'Main training: {main_dir}', flush=True)
        start = begin_measurement(device)
        main = train(
            data, initial, seed=args.main_seed, device=device, max_epochs=config['max_epochs']
        )
        timings = measurement(device, start)
        ids = main.load_ensemble_member_ids('greedy')
        selected = {
            'hyperparameters': main.load_per_model_hyperparameters(ids.tolist()),
            'common_model': main.load_common_model_kwargs(),
            'member_ids': ids.tolist(),
            'member_steps': main.load_ensemble_member_steps('greedy').tolist(),
        }
        if not selected['hyperparameters'] or main.get_training_loop_step() <= 0:
            raise ValueError('Main run did not produce a valid ensemble')
        main_record = {
            'member_ids': selected['member_ids'],
            'member_steps': selected['member_steps'],
            'training_steps': main.get_training_loop_step(),
            **timings,
        }
        save_json(main_dir / 'main.json', main_record)
        save_json(main_dir / 'selected_hyperparameters.json', selected['hyperparameters'])
        save_torch(main_dir / 'selection.pt', selected)
        save_json(main_dir / 'ensemble_history.json', main.load_ensemble_history('greedy'))
        save_json(main_dir / 'model_history.json', main.load_model_history())
        mark_complete(
            main_dir,
            fingerprint,
            [
                'main.json',
                'selected_hyperparameters.json',
                'selection.pt',
                'ensemble_history.json',
                'model_history.json',
            ],
        )
        del main
    else:
        print(f'Reusing checked main selection: {main_dir}', flush=True)
    selected = torch.load(main_dir / 'selection.pt', map_location='cpu', weights_only=False)
    main_record = json.loads((main_dir / 'main.json').read_text())
    if (
        selected['member_ids'] != main_record['member_ids']
        or selected['member_steps'] != main_record['member_steps']
    ):
        raise ValueError('Saved selection and main record disagree')
    if selected['hyperparameters'] != json.loads(
        (main_dir / 'selected_hyperparameters.json').read_text()
    ):
        raise ValueError('Saved hyperparameters disagree')

    records = []
    y = raw['test']['y']
    for seed in args.seeds:
        directory, _ = completed_attempt(
            output / f'seed-{seed}', fingerprint, sha256(main_dir / 'selection.pt')
        )
        if directory is None:
            directory = new_attempt(output / f'seed-{seed}')
            print(f'Evaluation seed {seed}: {directory}', flush=True)
            start = begin_measurement(device)
            fitted = train(
                data,
                copy.deepcopy(selected['hyperparameters']),
                seed=seed,
                device=device,
                max_epochs=config['max_epochs'],
                common_model=copy.deepcopy(selected['common_model']),
            )
            timings = measurement(device, start)
            predictor = fitted.make_predictor(ensemble_names=['greedy']).to(device)
            proba = predict(predictor, data['test']['x_num'], device)
            if proba.shape != (len(y), 2) or not np.isfinite(proba).all():
                raise ValueError('Invalid test probabilities')
            scores = {
                'seed': seed,
                'accuracy': float(np.mean(proba.argmax(-1) == y)),
                'log_loss': float(-np.log(np.clip(proba[np.arange(len(y)), y], 1e-15, 1)).mean()),
                'training_steps': fitted.get_training_loop_step(),
                **timings,
            }
            np.savez_compressed(directory / 'test_predictions.npz', y_true=y, probabilities=proba)
            save_json(directory / 'result.json', scores)
            save_json(directory / 'ensemble_history.json', fitted.load_ensemble_history('greedy'))
            save_torch(directory / 'predictor.pt', predictor.cpu())
            validate_evaluation(directory, seed, y)
            mark_complete(
                directory,
                fingerprint,
                ['test_predictions.npz', 'result.json', 'ensemble_history.json', 'predictor.pt'],
                selection_sha=sha256(main_dir / 'selection.pt'),
            )
            del fitted, predictor
        else:
            print(f'Reusing checked evaluation seed {seed}: {directory}', flush=True)
        records.append(validate_evaluation(directory, seed, y))
    values = [row['accuracy'] for row in records]
    summary = {
        'status': 'complete',
        'fingerprint': fingerprint,
        'smoke': args.smoke,
        'note': 'Evaluation seeds share one initial selection; not independent selections.',
        'main': main_record,
        'evaluation': records,
        'mean_accuracy': float(np.mean(values)),
        'std_accuracy_ddof0': float(np.std(values)),
    }
    summary_path = output / 'summary.json'
    if summary_path.exists():
        if json.loads(summary_path.read_text()) != summary:
            raise ValueError('Existing summary differs; refusing to overwrite it')
    else:
        save_json(summary_path, summary)
    print(f'Artifacts saved: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-models', type=int, default=16, choices=[2, 16, 32, 64])
    parser.add_argument('--main-seed', type=int, default=0)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error('Evaluation seeds must be unique')
    if args.main_seed in args.seeds:
        parser.error('Main seed must differ from all evaluation seeds')
    run(args)
