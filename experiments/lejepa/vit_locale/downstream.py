"""Frozen challenge readouts, geometry, dense probes and external evaluations."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.cluster import KMeans

from ..downstream.common import identity, layer_info, load, normalize, rgb_images, spatial
from ..next_round import clevr_light, external_data, external_run, frozen
from ..next_round.frozen_readouts import readout_arrays, stage_maps
from ..sweep import atomic_json, digest
from .class_disjoint import DATA, development_index
from .method import spectrum
from .preflight import check_export

ROOT = Path('experiment_outputs/next-round/vit-locale')
VIT_KINDS = ('cls', 'gap', 'avgmax', 'avgmaxstd', 'cls_avgmaxstd', 'max2', 'block_means')


def vit_maps(model, x):
    _, maps = model.tokens(x, (5, 10))
    return dict(mid=maps[5], final=maps[10])


def spec_for(name):
    vit = name.startswith('vit-') or name == 'random-vit-tiny-p8'
    spec = dict(name=name, backbone='vit-tiny-p8' if vit else 'resnet9', seed=42)
    if not name.startswith('random-'):
        spec['checkpoint'] = str(ROOT / name / 'epoch200/encoder.ckpt')
    if vit:
        spec.update(spatial_adapter='experiments.lejepa.vit_locale.downstream:vit_maps',
                    layer_info={layer: dict(stride=8, center=4., rf=8) for layer in ('mid', 'final')})
    return spec


def pooled(model, x, spec, kinds):
    if spec['backbone'] == 'vit-tiny-p8':
        return model.pooled(x, kinds)
    z = readout_arrays(stage_maps(model, x, spec['backbone']), spec['backbone'])
    return {kind: z[kind] for kind in kinds}


def geometry(z, labels, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from ..downstream.semantic import unit

    z = z.astype('float64')
    normalized = unit(z)
    cos = normalized @ normalized.T
    i, j = np.triu_indices(len(z), 1)
    same = labels[i] == labels[j]
    distances = np.sqrt(np.maximum(0, (z*z).sum(1)[:, None] + (z*z).sum(1)[None, :] - 2*z @ z.T))
    distributions = {}
    for name, values in dict(cosine=cos[i, j], cosine_within=cos[i[same], j[same]],
                             cosine_between=cos[i[~same], j[~same]],
                             euclidean_within=distances[i[same], j[same]],
                             euclidean_between=distances[i[~same], j[~same]]).items():
        distributions[name] = dict(mean=float(values.mean()),
                                   quantiles=np.quantile(values, [0, .05, .25, .5, .75, .95, 1]).tolist())
    clusters = []
    for k in (4, 30):
        assigned = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(normalized)
        counts = np.stack([np.bincount(labels[assigned == q], minlength=30) for q in range(k)])
        clusters.append(dict(k=k, label_counts=counts.tolist(), assignments=assigned.tolist(),
                             purity=float(counts.max(1).sum()/len(labels))))
    coords = PCA(n_components=2).fit_transform(z)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(*coords.T, c=labels, s=9, cmap='turbo')
    axes[0].set(xlabel='PC 1', ylabel='PC 2', title='Development labels')
    bins = np.linspace(-1, 1, 61)
    axes[1].hist(cos[i[same], j[same]], bins=bins, density=True, histtype='step', label='Within class')
    axes[1].hist(cos[i[~same], j[~same]], bins=bins, density=True, histtype='step', label='Between classes')
    axes[1].set(xlabel='Cosine similarity', ylabel='Density')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / 'geometry.png')
    plt.close(fig)
    atomic_json(output / 'geometry.json', dict(
        **spectrum(torch.from_numpy(z)), distances=distributions, posthoc_clusters=clusters))


def challenge(model, spec, output, *, kinds=None, evaluate_global=True):
    from training_data import load_training_data
    from ..downstream import appearance, correspondence

    ids, labels, folds = development_index()
    ds = load_training_data(str(DATA))
    np.testing.assert_array_equal(labels, np.asarray(ds['label'])[ids])
    vit = spec['backbone'] == 'vit-tiny-p8'
    if kinds is None:
        kinds = VIT_KINDS if vit else ('max2', 'avgmax', 'avgmaxstd', 'all_means')
    rgb = rgb_images(ds, ids)
    batches, maps = {k: [] for k in kinds}, {'mid': [], 'final': []}
    with torch.inference_mode():
        for batch in rgb.split(32):
            x = normalize(batch.cuda())
            if evaluate_global:
                for kind, z in pooled(model, x, spec, kinds).items():
                    batches[kind].append(z.cpu().numpy())
            for layer, z in spatial(model, x, spec).items():
                maps[layer].append(z.cpu().permute(0, 2, 3, 1).numpy())
    if evaluate_global:
        features = {k: np.concatenate(v) for k, v in batches.items()}
        temporary = output / 'embeddings.tmp.npz'
        np.savez(temporary, row_ids=ids, **features)
        temporary.replace(output / 'embeddings.npz')
        for kind, z in features.items():
            frozen.evaluate_one(kind, z, labels, ids, folds, ds, output)
            if kind == kinds[0]:
                geometry(z, labels, output)
    colors = {layer: appearance.probe(np.concatenate(maps[layer]), appearance.targets(rgb, info),
                                      appearance.split_images(len(ids)))
              for layer, info in layer_info(spec).items()}
    atomic_json(output / 'local_rgb.json', colors)
    chosen = np.random.default_rng(42).choice(len(ids), 32, replace=False)
    result = correspondence.evaluate(model, spec, rgb_images(ds, ids[chosen], size=192),
                                     output / 'correspondence')
    if vit:
        result['rf_policy'] = ('Require visibility of each 8x8 patch anchor in both views. '
                               'Self-attention has global context, which can include warped borders. '
                               'Learned positional embeddings are interpolated to 24x24.')
    atomic_json(output / 'correspondence.json', result)


def external_dataset(task, folder):
    if task == 'clevr':
        return clevr_light.dataset(folder)
    ds = external_data.Dataset(task)
    external_run.overlap_screen(ds, folder)
    plan = dict(ds.plan(), overlap_sha256=digest(folder / 'overlap.json'))
    source = external_run.ROOT / task / 'dataset.json'
    if plan != json.loads(source.read_text()):
        raise ValueError(f'{task} differs from historical dataset protocol')
    atomic_json(folder / 'dataset.json', plan)
    return ds


def external(model, spec, task, output, *, kinds=None):
    from PIL import Image
    from ..next_round.external_probe import fewshot, probe

    output.mkdir(parents=True, exist_ok=True)
    ds = external_dataset(task, output)
    vit = spec['backbone'] == 'vit-tiny-p8'
    if kinds is None:
        kinds = ('cls', 'avgmaxstd', 'block_means') if vit else ('max2', 'avgmaxstd', 'all_means')
    plan = dict(identity(spec), dataset_sha256=digest(output / 'dataset.json'), kinds=list(kinds),
                source_sha256=digest(__file__))
    meta = output / 'features.json'
    if meta.exists():
        former = json.loads(meta.read_text())
        assert former['plan'] == plan
        assert all(digest(output / f'{k}.npy') == v for k, v in former['sha256'].items())
    else:
        arrays = {}
        start = time.monotonic()
        with torch.inference_mode():
            for begin in range(0, len(ds), 32):
                images = [np.asarray(ds.image(i).resize((96, 96), Image.Resampling.BILINEAR),
                                     dtype=np.float32) / 255
                          for i in range(begin, min(begin+32, len(ds)))]
                x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).cuda()
                for kind, z in pooled(model, normalize(x), spec, kinds).items():
                    if kind not in arrays:
                        arrays[kind] = np.lib.format.open_memmap(output / f'{kind}.npy', mode='w+',
                                                               shape=(len(ds), z.shape[1]), dtype='float32')
                    a = z.cpu().numpy()
                    assert np.isfinite(a).all()
                    arrays[kind][begin:begin+len(a)] = a
        for arr in arrays.values():
            arr.flush()
        atomic_json(meta, dict(plan=plan, seconds=time.monotonic()-start,
                               sha256={k: digest(output / f'{k}.npy') for k in kinds}))
    for kind in kinds:
        x = np.load(output / f'{kind}.npy', mmap_mode='r')
        for i, endpoint in enumerate(('count', 'distance') if task == 'clevr' else (task,)):
            y = ds.labels[:, i] if task == 'clevr' else ds.labels
            for split, roles in getattr(ds, 'split_sets', {'official': ds.splits}).items():
                path = output / f'{kind}-{endpoint}-{split}'
                result_path = path.with_suffix('.json')
                if result_path.exists():
                    continue
                result = probe(x, y, roles, path.with_suffix('.npz'))
                if task == 'cifar100' and kind in (kinds[0], 'avgmaxstd'):
                    path.mkdir(exist_ok=True)
                    result['fewshot'] = fewshot(x, y, roles, path)
                atomic_json(result_path, result)


def candidates(model, spec, output, *, kinds=None, verify_cache=False, validated_sha=None):
    if spec['backbone'] != 'vit-tiny-p8' or not spec.get('checkpoint'):
        if kinds is not None:
            raise ValueError('Candidate exports require a trained ViT')
        return
    import subprocess
    import sys
    from torch import nn

    class Readout(nn.Module):
        def __init__(self, encoder, kind):
            super().__init__()
            self.encoder, self.kind = encoder, kind

        def forward(self, image):
            return self.encoder.pooled(image, [self.kind])[self.kind]

    if kinds is None:
        kinds = ('cls', 'avgmaxstd', 'cls_avgmaxstd') if spec['name'].endswith('sigreg-200') else ('cls', 'block_means')
    device = next(model.parameters()).device
    for kind in kinds:
        path = output / f'{kind}.onnx'
        official = path.with_suffix('.official.log')
        if validated_sha is None:
            details = check_export(Readout(model, kind), path)
            with official.open('w') as log:
                subprocess.run([sys.executable, '-m', 'experiments.lejepa.next_round.frozen_validate',
                                str(path)], stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            if digest(path) != validated_sha or 'All checks passed.' not in official.read_text():
                raise ValueError('Existing ONNX does not match the validated artifact')
            cpu = json.loads(subprocess.check_output([
                sys.executable, '-m', 'experiments.lejepa.next_round.final_cpu_benchmark', str(path)], text=True))
            details = dict(bytes=path.stat().st_size, sha256=validated_sha, cpu=cpu)
        if verify_cache:
            from io import BytesIO
            import onnxruntime as ort
            import pyarrow.parquet as pq
            from PIL import Image, ImageOps
            from ..cross_validate import probe_embeddings

            ids, labels, folds = development_index()
            with np.load(output / 'embeddings.npz') as cache:
                np.testing.assert_array_equal(ids, cache['row_ids'])
                expected = cache[kind]
            records = pq.read_table(DATA, columns=['image']).take(ids).column('image').to_pylist()
            decoded = []
            for row in records:
                with Image.open(BytesIO(row['bytes'])) as image:
                    decoded.append({'image': ImageOps.exif_transpose(image).convert('RGB')})
            x = normalize(rgb_images(decoded, np.arange(len(decoded)))).numpy()
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
            actual = np.concatenate([session.run(None, {'image': x[i:i+32]})[0]
                                     for i in range(0, len(x), 32)])
            assert np.isfinite(actual).all() and np.all(actual[:, expected.shape[1]:] == 0)
            actual_native = actual[:, :expected.shape[1]]
            delta = np.abs(actual_native - expected)
            cosine = np.sum(actual_native * expected, axis=1) / (
                np.linalg.norm(actual_native, axis=1) * np.linalg.norm(expected, axis=1))
            metrics, *_ = probe_embeddings(actual, labels, folds)
            details.update(**identity(spec), cached_comparison=dict(
                rows=len(ids), max_abs_difference=float(delta.max()), mean_abs_difference=float(delta.mean()),
                minimum_cosine=float(cosine.min())),
                onnx_development=dict(accuracy=metrics['accuracy'],
                                      official_local_loo_accuracy=metrics['official_local_loo_accuracy']))
        atomic_json(path.with_suffix('.json'), dict(details, official_checks=True))
    model.to(device)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('name')
    parser.add_argument('--export-readout', choices=VIT_KINDS)
    parser.add_argument('--validated-sha', help='Reuse the exact artifact after successful official checks')
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    torch.set_num_threads(2)
    spec = spec_for(args.name)
    output = ROOT / 'downstream' / args.name
    output.mkdir(parents=True, exist_ok=True)
    if args.export_readout:
        candidates(load(spec, 'cpu'), spec, output, kinds=(args.export_readout,), verify_cache=True,
                   validated_sha=args.validated_sha)
        return
    atomic_json(output / 'encoder.json', identity(spec))
    model = load(spec, 'cuda')
    from ..downstream import segmentation
    phases = [('challenge', lambda: challenge(model, spec, output)),
              ('exports', lambda: candidates(model, spec, output)),
              ('pet', lambda: segmentation.run(spec, output_root=ROOT / 'pet')),
              *[(task, lambda task=task: external(model, spec, task, output / task))
                for task in ('dtd', 'cifar100', 'clevr')]]
    statuses = {}
    for phase, operation in phases:
        start = time.monotonic()
        try:
            operation()
            statuses[phase] = {'status': 'complete'}
        except Exception as error:
            import traceback
            traceback.print_exc()
            statuses[phase] = {'status': 'failed', 'error': str(error)}
        statuses[phase]['seconds'] = time.monotonic() - start
        atomic_json(output / 'status.json', statuses)
    if any(s['status'] == 'failed' for s in statuses.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
