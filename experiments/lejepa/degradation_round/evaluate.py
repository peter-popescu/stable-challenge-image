"""Compare the matched 400-epoch arms using fixed clean and corrupted probes."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import traceback

import numpy as np
from PIL import Image
import torch

from evaluate import Ridge
from training_data import load_training_data
from ..cnn_round.downstream import exports
from ..cnn_round.report import endpoint
from ..degradation import degrade
from ..downstream import segmentation
from ..downstream.common import identity, load, normalize
from ..error_analysis import classification_summary
from ..next_round.storage_guard import require_free_space
from ..sweep import atomic_json, digest
from ..vit_locale import downstream as suite
from ..vit_locale.class_disjoint import DATA, FOLDS, development_index
from .preflight import CONTROL

KINDS = ('gap', 'avgmaxstd', 'all_means')
CORRUPTIONS = {
    'resize': (0.65, 0.40),
    'blur': (0.75, 1.5),
    'noise': (0.04, 0.08),
    'jpeg': (55, 30),
}
SEED = 42


def image_batches(ds, ids, kind=None, severity=None, seed=SEED):
    for offset in range(0, len(ids), 32):
        batch = []
        for row in ids[offset:offset + 32]:
            image = ds[int(row)]['image'].convert('RGB').resize((96, 96), Image.Resampling.BILINEAR)
            if kind is not None:
                generator = torch.Generator().manual_seed(seed + int(row)) if kind == 'noise' else None
                image = degrade(image, kind, severity, generator)
            batch.append(np.asarray(image, dtype=np.float32) / 255)
        yield normalize(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).cuda())


def embeddings(model, spec, ds, ids, kind=None, severity=None, seed=SEED):
    values = {readout: [] for readout in KINDS}
    with torch.inference_mode():
        for x in image_batches(ds, ids, kind, severity, seed):
            for readout, z in suite.pooled(model, x, spec, KINDS).items():
                values[readout].append(z.cpu().numpy())
    return {readout: np.concatenate(parts) for readout, parts in values.items()}


def robustness(model, spec, output):
    ids, labels, folds = development_index()
    ds = load_training_data(str(DATA))
    np.testing.assert_array_equal(labels, np.asarray(ds['label'])[ids])
    clean = embeddings(model, spec, ds, ids)
    cases = {name: dict(clean_to_clean=None, corruptions={}) for name in KINDS}
    clean_probes = {}
    predictions = dict(row_ids=ids, folds=folds, labels=labels)

    def pad(features):
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite corruption embedding')
        return np.pad(features, ((0, 0), (0, 1024 - features.shape[1])))

    def score(features, probes):
        predicted = np.empty_like(labels)
        for fold, probe in enumerate(probes):
            test = folds == fold
            predicted[test] = probe.predict(features[test])
        metrics, _ = classification_summary(labels, predicted)
        return {k: metrics[k] for k in ('accuracy', 'macro_accuracy')}, predicted

    for readout, z in clean.items():
        features = pad(z)
        probes = [Ridge().fit(features[folds != f], labels[folds != f]) for f in range(5)]
        clean_probes[readout] = probes
        cases[readout]['clean_to_clean'], predictions[f'{readout}_clean'] = score(features, probes)
    for kind, severities in CORRUPTIONS.items():
        for level, severity in enumerate(severities, start=1):
            case = f'{kind}_{level}'
            # Both models see identical per-image realizations. Noise shares the
            # same standard-normal draw across severities, scaled by severity.
            for readout, z in embeddings(model, spec, ds, ids, kind, severity).items():
                features = pad(z)
                refit = [Ridge().fit(features[folds != f], labels[folds != f]) for f in range(5)]
                result = dict(severity=severity)
                for protocol, probes in [('clean_to_corrupted', clean_probes[readout]),
                                         ('corrupted_to_corrupted', refit)]:
                    result[protocol], predictions[f'{readout}_{case}_{protocol}'] = score(features, probes)
                cases[readout]['corruptions'][case] = result
    for row in cases.values():
        row['corruption_mean_accuracy'] = {
            protocol: mean(case[protocol]['accuracy'] for case in row['corruptions'].values())
            for protocol in ('clean_to_corrupted', 'corrupted_to_corrupted')
        }
    np.savez(output / 'corruption-predictions.npz', **predictions)
    atomic_json(output / 'corruption.json', dict(**identity(spec), seed=SEED,
                data_sha256=digest(DATA), folds_sha256=digest(FOLDS), readouts=cases,
                policy_sha256=digest(Path(__file__).resolve().parent.parent / 'degradation.py')))


def best_exports(model, spec, output):
    scores = {
        kind: json.loads((output / 'conditions' / kind / 'results.json').read_text())
        ['semantic']['classification']['accuracy'] for kind in KINDS
    }
    kinds = tuple(dict.fromkeys(('gap', max(KINDS, key=scores.__getitem__))))
    exports(model, spec, kinds, output)


def comparison(root, names):
    rows = {name: endpoint(root, name) for name in names}
    for name, row in rows.items():
        path = root / name / 'corruption.json'
        row['corruption'] = json.loads(path.read_text())['readouts'] if path.exists() else {}
    atomic_json(root / 'comparison.json', rows)
    lines = ['# Compact ResNet-18 degradation experiment', '',
             '| Model | Readout | Clean five-fold | Macro | LOO | 5-shot | Retrieval mAP | ARI | NMI |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in rows.items():
        for kind, m in row['readouts'].items():
            lines.append(f"| {name} | {kind} | {m['five_fold']:.2%} | {m['macro']:.2%} | "
                         f"{m['loo']:.2%} | {m['fewshot5']:.2%} | {m['retrieval']:.3f} | "
                         f"{m['ari']:.3f} | {m['nmi']:.3f} |")
    lines += ['', '## Corruption robustness', '',
              '| Model | Readout | Clean → clean | Clean → corrupted | Corrupted → corrupted |',
              '|---|---|---:|---:|---:|']
    for name, row in rows.items():
        for kind, m in row['corruption'].items():
            avg = m['corruption_mean_accuracy']
            lines.append(f"| {name} | {kind} | {m['clean_to_clean']['accuracy']:.2%} | "
                         f"{avg['clean_to_corrupted']:.2%} | {avg['corrupted_to_corrupted']:.2%} |")
    lines += ['', 'Corruption columns average the eight fixed conditions equally. Each clean probe is '
              'reused across all eight conditions. Per-condition scores and paired predictions are saved.',
              '', '## Ordinary external transfer and dense probes', '',
              '| Task / readout / split | Control | Degradation | Change |',
              '|---|---:|---:|---:|']
    control, candidate = (rows[name] for name in names)
    pairs = []
    for task in sorted(control['external'].keys() & candidate['external'].keys()):
        pairs.append((task, control['external'][task]['accuracy'], candidate['external'][task]['accuracy'], 'accuracy'))
    for layer in sorted(control['pet'].keys() & candidate['pet'].keys()):
        pairs.append((f'Pet {layer} mIoU', control['pet'][layer]['miou'], candidate['pet'][layer]['miou'], 'miou'))
    for layer in sorted(control['local_rgb'].keys() & candidate['local_rgb'].keys()):
        pairs.append((f'Local RGB {layer} R²', control['local_rgb'][layer], candidate['local_rgb'][layer], 'r2'))
    key = lambda r: (r['layer'], r['transform'])
    a = {key(r): r['pck8'] for r in control['correspondence']}
    b = {key(r): r['pck8'] for r in candidate['correspondence']}
    for layer, transform in sorted(a.keys() & b.keys()):
        pairs.append((f'Correspondence {layer} {transform} PCK@8', a[layer, transform], b[layer, transform], 'pck'))
    for task, a, b, metric in pairs:
        values = f'{a:.3f} | {b:.3f} | {b-a:+.3f}' if metric == 'r2' else f'{a:.2%} | {b:.2%} | {100*(b-a):+.2f} pp'
        lines.append(f'| {task} | {values} |')
    lines += ['', 'Results describe one training seed. Corruptions use the same operation families as training.',
              '', 'See [comparison.json](comparison.json) for phase status, detailed metrics, and validated export metadata.']
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run evaluation in Slurm')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    require_free_space(args.output)
    root = args.output / 'evaluation'
    names = ('tuned-control', 'degradation')
    failures = []
    for name, folder in zip(names, (CONTROL, args.output)):
        for epoch in (100, 200, 300, 400):
            step = epoch * 58
            path = folder / 'checkpoints' / f'retained-epoch-{epoch-1:03d}-step-{step}.ckpt'
            if not path.is_file():
                raise FileNotFoundError(path)
        spec = dict(name=name, backbone='resnet18', checkpoint=str(path), seed=42)
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        record = identity(spec)
        marker = output / 'encoder.json'
        if marker.exists() and json.loads(marker.read_text()) != record:
            raise ValueError('Checkpoint identity changed for existing evaluation')
        atomic_json(marker, record)
        model = load(spec, 'cuda')
        phases = {
            'challenge': lambda: suite.challenge(model, spec, output, kinds=KINDS),
            'corruption': lambda: robustness(model, spec, output),
            'pet': lambda: segmentation.run(spec, output_root=root / 'pet'),
            **{task: lambda task=task: suite.external(model, spec, task, output / task, kinds=KINDS)
               for task in ('dtd', 'cifar100', 'clevr')},
        }
        if name == 'degradation':
            phases['exports'] = lambda: best_exports(model, spec, output)
        status_path = output / 'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        for phase, operation in phases.items():
            if status.get(phase, {}).get('status') == 'complete':
                continue
            try:
                operation()
            except Exception as error:
                traceback.print_exc()
                status[phase] = dict(status='failed', error=repr(error))
                failures.append(f'{name}/{phase}')
            else:
                status[phase] = dict(status='complete')
            atomic_json(status_path, status)
        del model
    comparison(root, names)
    if failures:
        raise RuntimeError(f'Incomplete evaluation phases: {failures}')


if __name__ == '__main__':
    main()
