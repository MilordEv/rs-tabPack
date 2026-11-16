"""Read saved results, verify metrics and build review figures. No training."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.facecolor': 'white',
                     'savefig.facecolor': 'white', 'axes.grid': True,
                     'grid.alpha': .2, 'axes.axisbelow': True})
BLUE, TEAL, ORANGE = '#205b94', '#138a83', '#d4842d'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(z, name):
    return json.loads(z.read(name))


def verify_archive(filename, expected, dataset):
    path = ROOT / 'results/archives' / filename
    assert sha(path.read_bytes()) == expected
    rows, metric_count, markers, loss_deltas = [], 0, 0, []
    y_canonical = np.load(ROOT / 'data' / dataset / 'Y_test.npy').reshape(-1)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names = z.namelist()
        for name in names:
            if name.endswith('/complete.json'):
                marker = load_json(z, name)
                prefix = name.rsplit('/', 1)[0]
                for relative, digest in marker['files'].items():
                    assert sha(z.read(prefix + '/' + relative)) == digest
                markers += 1
            if name.endswith('/test_predictions.npz'):
                row = load_json(z, name.rsplit('/', 1)[0] + '/result.json')
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as p:
                    y = p['y_true'].reshape(-1)
                    assert np.array_equal(y, y_canonical)
                    if dataset == 'california':
                        pred = p['y_pred'].reshape(-1)
                        score = float(np.sqrt(np.mean((pred.astype('float64') - y) ** 2)))
                        assert np.isclose(score, row['test_rmse'], rtol=1e-12, atol=0)
                    else:
                        prob = p['probabilities']
                        assert prob.shape == (len(y), 2) and np.isfinite(prob).all()
                        assert prob.min() >= 0 and prob.max() <= 1
                        assert np.allclose(prob.sum(1), 1, rtol=0, atol=3e-7)
                        score = float(np.mean(prob.argmax(1) == y))
                        assert np.isclose(score, row['accuracy'], rtol=0, atol=1e-12)
                        loss = float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-15, 1)).mean())
                        delta = abs(loss - row['log_loss'])
                        assert delta <= 1e-7
                        loss_deltas.append(delta)
                metric_count += 1
            if name.endswith('/summary.json'):
                prefix = name.rsplit('/', 1)[0]
                config = load_json(z, prefix + '/config.json')
                summary = load_json(z, name)
                key = 'test_rmse_by_seed' if dataset == 'california' else 'evaluation'
                metric = 'test_rmse' if dataset == 'california' else 'accuracy'
                values = [r[metric] for r in summary[key]]
                mean, sd = float(np.mean(values)), float(np.std(values))
                assert len(values) == 3
                assert np.isclose(mean, summary['test_rmse_mean' if dataset == 'california' else 'mean_accuracy'], atol=1e-12, rtol=0)
                assert np.isclose(sd, summary['test_rmse_std_ddof0' if dataset == 'california' else 'std_accuracy_ddof0'], atol=1e-12, rtol=0)
                main = summary['main']
                rows.append({'models': config['n_models'], 'main_seed': config['main_seed'],
                             'mean': mean, 'sd': sd, 'values': values,
                             'seconds': main['wall_seconds'], 'memory': main['peak_cuda_allocated_mib'],
                             'retraining_seconds': sum(r['wall_seconds'] for r in summary[key]),
                             'source': name})
        selection_files = [n for n in names if n.endswith('/selected.pt')]
        for name in selection_files:
            main = load_json(z, name.rsplit('/', 1)[0] + '/main.json')
            assert sha(z.read(name)) == main['selected_sha256']
    return sorted(rows, key=lambda r: (r['main_seed'], r['models'])), {
        'file': filename, 'sha256': expected, 'bytes': path.stat().st_size,
        'predictions_checked': metric_count, 'completion_manifests': markers,
        'selected_hashes': len(selection_files), 'summary_count': len(rows),
        'max_log_loss_delta': max(loss_deltas, default=0),
        'test_labels_equal_canonical': True}


cal, cal_audit = verify_archive('tabpack-t4-complete.zip', 'b6599ab754363cd9f0f0dc5936e845d69c5752c7183fc07003395c9571750eab', 'california')
higgs, higgs_audit = verify_archive('higgs-t4-results.zip', '03af07d41ea3b6e961f28e49dbde55215e39a8c0b16741cfbc814732a2cdce58', 'higgs')

architecture = []
architecture_dirs = ['mps-two-model-activations', 'mps-two-model-silu', 'mps-widths-single-two-trials']
arch_pred, arch_markers = 0, 0
y_arch = np.load(ROOT / 'data/california/Y_test.npy').reshape(-1)
for dirname in architecture_dirs:
    directory = ROOT / 'results/architecture' / dirname
    for path in directory.rglob('manifest.json'):
        marker = json.loads(path.read_text())
        for name, expected in marker['files'].items():
            assert sha((path.parent / name).read_bytes()) == expected
        arch_markers += 1
    for path in directory.rglob('result.json'):
        pred_path = path.parent / 'predictions.npz'
        if not pred_path.exists():
            continue
        row = json.loads(path.read_text())
        with np.load(pred_path, allow_pickle=False) as p:
            y = p['y_true'].reshape(-1)
            assert np.array_equal(y, y_arch)
            pred = p['y_pred'].reshape(-1)
            value = float(np.sqrt(np.mean((pred.astype('float64') - y) ** 2)))
            assert np.isclose(value, row['test_rmse'], rtol=1e-12, atol=0)
        arch_pred += 1
        # Use the width job's repeated ReLU as the common reference.
        if dirname == 'mps-two-model-activations' and row['variant'] == 'relu':
            continue
        architecture.append({**row, 'source': str(path.relative_to(ROOT))})

architecture.sort(key=lambda r: (r['variant'], r['seed']))
cal_paired = [r for r in cal if r['main_seed'] in (10, 20)]
by_cal = {(r['main_seed'], r['models']): r for r in cal}
cal_aggregate = []
for models in (16, 32, 64):
    selected = [r for r in cal_paired if r['models'] == models]
    cal_aggregate.append({'models': models, **{k: float(np.mean([r[k] for r in selected])) for k in ('mean', 'seconds', 'memory')}})
by_arch = {(r['seed'], r['variant']): r for r in architecture}
variants = ['relu', 'gelu', 'silu', 'width_256', 'width_512', 'single_matched']
arch_summary = []
for variant in variants:
    rs = [by_arch[(seed, variant)] for seed in (0, 1, 2)]
    vals = [r['test_rmse'] for r in rs]
    diffs = [by_arch[(seed, variant)]['test_rmse'] - by_arch[(seed, 'relu')]['test_rmse'] for seed in (0, 1, 2)]
    arch_summary.append({'variant': variant, 'mean': float(np.mean(vals)), 'sd': float(np.std(vals)),
                         'paired_deltas': diffs, 'mean_delta': float(np.mean(diffs)),
                         'seconds_mean': float(np.mean([r['train_seconds'] for r in rs]))})

# Every visible point is a saved result; error bars are conditional population SD, not CI.
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout='constrained')
for seed, color in ((10, BLUE), (20, TEAL)):
    rs = [by_cal[(seed, m)] for m in (16, 32, 64)]
    axes[0].errorbar([16, 32, 64], [r['mean'] for r in rs], yerr=[r['sd'] for r in rs],
                     marker='o', capsize=4, color=color, label=f'Отбор seed {seed}')
axes[0].set(title='California: два парных отбора', ylabel='Test RMSE ↓')
rs = sorted(higgs, key=lambda r:r['models'])
axes[1].errorbar([16, 32, 64], [100*r['mean'] for r in rs], yerr=[100*r['sd'] for r in rs],
                 marker='o', capsize=4, color=BLUE, label='Отбор seed 0')
axes[1].set(title='Higgs: один отбор на размер', ylabel='Test accuracy, % ↑')
for ax in axes:
    ax.set_xticks([16, 32, 64]); ax.set_xlabel('Исходных моделей'); ax.legend(frameon=False, fontsize=10)
fig.savefig(OUT / '01_quality.png', dpi=180); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), layout='constrained')
for rs, label, color in ((cal_aggregate, 'California, среднее по двум отборам', BLUE), (higgs, 'Higgs, один отбор', TEAL)):
    rs = sorted(rs, key=lambda r:r['models'])
    axes[0].plot([r['models'] for r in rs], [r['seconds'] for r in rs], 'o-', color=color, label=label)
    axes[1].plot([r['models'] for r in rs], [r['memory'] for r in rs], 'o-', color=color, label=label)
axes[0].set(title='Время основного train + selection', ylabel='Секунды')
axes[1].set(title='Пик выделенной памяти CUDA', ylabel='MiB (allocator)')
for ax in axes:
    ax.set_xticks([16,32,64]); ax.set_xlabel('Исходных моделей'); ax.legend(frameon=False, fontsize=8)
fig.savefig(OUT / '02_cost.png', dpi=180); plt.close(fig)

labels = {'gelu':'GELU 384', 'silu':'SiLU 384', 'width_256':'ReLU 256', 'width_512':'ReLU 512', 'single_matched':'Одна MLP'}
fig, ax = plt.subplots(figsize=(11.5,4.6), layout='constrained')
ax.axvline(0, color='#73818c', lw=1.3)
for i, variant in enumerate(labels):
    vals = [by_arch[(s, variant)]['test_rmse'] - by_arch[(s,'relu')]['test_rmse'] for s in (0,1,2)]
    ax.plot([min(vals),max(vals)], [i,i], color='#bfc9d4', linewidth=2)
    for seed, val, color in zip((0,1,2),vals,(BLUE,TEAL,ORANGE)):
        ax.scatter(val, i + (seed-1)*.09, color=color, s=55, label=f'seed {seed}' if i==0 else None)
ax.set_yticks(range(len(labels)),list(labels.values())); ax.invert_yaxis()
ax.set(title='Архитектурный пилот: разница RMSE относительно ReLU 384',
       xlabel='Δ RMSE: левее нуля — лучше ReLU 384; правее — хуже')
ax.legend(frameon=False, loc='lower right')
fig.savefig(OUT/'03_architecture.png',dpi=180);plt.close(fig)

analysis = {'california':cal, 'california_paired_aggregate':cal_aggregate, 'higgs':higgs,
            'architecture':architecture, 'architecture_summary':arch_summary,
            'verification':{'california':cal_audit,'higgs':higgs_audit,
                            'architecture':{'prediction_files':arch_pred,'cell_manifests':arch_markers,
                                            'unique_variant_seed_results':len(architecture)}}}
(OUT/'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'california_paired':cal_aggregate,'architecture_summary':arch_summary,
                  'verification':analysis['verification']},ensure_ascii=False,indent=2))
