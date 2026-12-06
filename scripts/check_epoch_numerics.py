#!/usr/bin/env python3
"""Shape-matched numerical observations; no selection or quality/performance claims.
Run after main GPU jobs. Each dtype pair finishes before the next starts.
--quick is a CPU plumbing smoke test.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src')]

import numpy as np
import sklearn
import torch

from epoch_training import _EpochEngine
from seminar_tabpack import load_raw, preprocess, sample_hyperparameters, validate_sources
from tabpack_own import PackedMLP


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    return float(value) if np.isfinite(float(value)) else None


def run_arm(initial, hp, data, args, dtype, execution):
    engine = _EpochEngine(
        copy.deepcopy(initial).to(args.device), hp, dtype, seed=args.seed, execution=execution
    )
    losses = [
        float(engine.train_epoch(data['train']['x_num'], data['train']['y'], args.batch_size)[0])
        for _ in range(args.epochs)
    ]
    engine.model.eval()
    with torch.inference_mode():
        predictions = engine.model(data['val']['x_num']).cpu()
    models = engine.model.models
    parameters = [
        {
            name: value[i if execution == 'packed' else 0].detach().cpu().clone()
            for name, value in models[0 if execution == 'packed' else i].named_parameters()
        }
        for i in range(len(hp))
    ]
    audit = engine.audit()
    finite = bool(np.isfinite(losses).all() and torch.isfinite(predictions).all())
    finite = finite and all(torch.isfinite(v).all().item() for p in parameters for v in p.values())
    record = dict(
        initial_sha256=audit['initial_state_sha256'],
        rng_states=audit['random_stream_states_sha256'],
        optimizer_steps=audit['optimizer_steps_by_model'],
        finite=finite,
        final_batch_losses=[number(value) for value in losses],
    )
    del engine, models
    gc.collect()
    if torch.device(args.device).type == 'cuda':
        torch.cuda.empty_cache()
    return record, parameters, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--n-models', type=int, default=16)
    parser.add_argument('--width', type=int, default=384)
    parser.add_argument('--train-rows', type=int, default=1024)
    parser.add_argument('--val-rows', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    if args.quick:
        args.n_models, args.width, args.train_rows, args.val_rows, args.epochs = 2, 32, 64, 32, 1
    counts = 'n_models width train_rows val_rows epochs batch_size'.split()
    if any(vars(args)[key] < 1 for key in counts):
        parser.error('Model, width, row, epoch and batch counts must be positive')
    if torch.device(args.device).type not in ('cpu', 'cuda'):
        parser.error('Only CPU and CUDA are supported')
    output = args.output.resolve()
    artifacts = output.with_name(output.stem + '_artifacts')
    if output.exists() or artifacts.exists():
        parser.error('Output and sibling artifacts directory must both be fresh')
    provenance = validate_sources(ROOT)
    # Fit on all canonical train rows before taking the diagnostic subset.
    data, preprocessing = preprocess(load_raw(ROOT, include_test=False), seed=0)
    for split, rows in [('train', args.train_rows), ('val', args.val_rows)]:
        if rows > len(data[split]['y']):
            parser.error(f'{split} row limit exceeds canonical split')
        data[split] = {key: value[:rows] for key, value in data[split].items()}
    hp = sample_hyperparameters(args.n_models, args.seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        initial = PackedMLP(hp, n_features=data['train']['x_num'].shape[1], width=args.width)
    artifacts.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    sources = (
        'scripts/check_epoch_numerics.py src/epoch_training.py src/own_training.py '
        'src/tabpack_own.py src/seminar_tabpack.py requirements.txt '
        'vendor/SOURCE.json data/california/SOURCE.json'
    ).split()
    for name in sources:
        target = artifacts / 'sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        source_hashes[name] = sha256(target)
    snapshot = dict(data=data, preprocessing=preprocessing, hyperparameters=hp)
    snapshot['initial_state'] = initial.state_dict()
    torch.save(snapshot, artifacts / 'inputs.pt')
    device = torch.device(args.device)
    data = {s: {k: v.to(device) for k, v in values.items()} for s, values in data.items()}
    result = dict(
        purpose='Numerical diagnostic only; differences are observations, not quality or speed claims.',
        quick_smoke_only=args.quick,
        config=dict(
            vars(args),
            output=str(output),
            preprocessing_seed=0,
            fit_rows=13209,
            subset='first rows after full-train preprocessing',
        ),
        provenance=provenance,
        source_sha256=source_hashes,
        inputs_sha256=sha256(artifacts / 'inputs.pt'),
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        ),
        numerical_settings=dict(
            matmul_precision=torch.get_float32_matmul_precision(),
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
            tf32_cudnn=torch.backends.cudnn.allow_tf32,
        ),
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        pairs={},
    )
    passed = True
    for dtype in ('float32', 'bfloat16'):
        p, pp, py = run_arm(initial, hp, data, args, dtype, 'packed')
        s, sp, sy = run_arm(initial, hp, data, args, dtype, 'sequential')
        difference = (py - sy).double()
        pair = dict(
            packed=p,
            sequential=s,
            initial_equal=p['initial_sha256'] == s['initial_sha256'],
            rng_equal=p['rng_states'] == s['rng_states'],
            steps_equal=p['optimizer_steps'] == s['optimizer_steps'],
            parameter_max_abs=number(
                max(float((pp[i][k] - sp[i][k]).abs().max()) for i in range(len(hp)) for k in pp[i])
            ),
            prediction_max_abs=number(difference.abs().max()),
            prediction_relative_l2=number(difference.norm() / py.double().norm().clamp_min(1e-30)),
        )
        passed &= all(
            [p['finite'], s['finite']]
            + [pair[k] for k in ('initial_equal', 'rng_equal', 'steps_equal')]
        )
        result['pairs'][dtype] = pair
        print(f'{dtype}: {json.dumps(pair, allow_nan=False)}', flush=True)
        del p, s, pp, sp, py, sy, difference
        gc.collect()
    result['invariants_passed'] = bool(passed)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Saved observations: {output}', flush=True)
    if not passed:
        raise SystemExit('Nonfinite values or mismatched initialization/RNG/steps; inspect JSON')


if __name__ == '__main__':
    main()
