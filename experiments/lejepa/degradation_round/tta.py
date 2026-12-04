"""Sweep deterministic views on the December 4 frozen checkpoints in one Slurm job."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import Ridge
from training_data import load_training_data
from ..downstream.common import load
from ..next_round.frozen_readouts import MultiReadout, readout_arrays, stage_maps
from ..sweep import atomic_json, digest
from ..vit_locale.class_disjoint import DATA, FOLDS, development_index
from .candidates import AVGMAX, ROOT, combine, export_candidate, fit_probes, score
from .evaluate import CORRUPTIONS, image_batches

# Crop sizes are in input pixels. Five-crop uses the four 84px corners and center.
CROPS = {
    'center90': (3, 3, 90), 'center84': (6, 6, 84), 'center78': (9, 9, 78),
    'top_left': (0, 0, 84), 'top_right': (0, 12, 84),
    'bottom_left': (12, 0, 84), 'bottom_right': (12, 12, 84),
}
FIVE = ('center84', 'top_left', 'top_right', 'bottom_left', 'bottom_right')


def with_flips(views):
    return (*views, *(f'{name}_flip' for name in views))


RECIPES = {
    'original': ('original',),
    'flip': with_flips(('original',)),
    **{name: ('original', name) for name in ('center90', 'center84', 'center78')},
    **{f'{name}_flip': with_flips(('original', name)) for name in ('center90', 'center84', 'center78')},
    'zoom_out': ('original', 'out84'),
    'five_crop': FIVE,
    'five_crop_flip': with_flips(FIVE),
}
# Archives supply checkpoint provenance, the existing 1-view scores and the
# exact validated ONNX files used for the paired latency comparisons.
MODELS = {
    'baseline': ('frozen-r18', 'last_two_avgmax', None),
    'distill-high': ('eval-distill-high', 'last_two_avgmax', None),
    'r18-d15-400': ('eval-r18-d15-400', 'last_two_avgmax', None),
    'r18-d30-800': ('eval-r18-d30-800', 'avgmaxstd', None),
    'r9-pair': ('r9-pairs', 'tuned-400-seed43-unit', 'tuned-400-seed43'),
}


def resize(x, side):
    return F.interpolate(x, size=(side, side), mode='bilinear', align_corners=False)


def view(x, name):
    base = name.removesuffix('_flip')
    if base in CROPS:
        top, left, side = CROPS[base]
        x = resize(x[..., top:top + side, left:left + side], 96)
    elif base == 'out84':
        x = F.pad(resize(x, 84), (6, 6, 6, 6), mode='replicate')
    elif base != 'original':
        raise ValueError(f'Unknown view {name}')
    return x.flip(-1) if name.endswith('_flip') else x


def configurations(pair):
    yield 'original', 'raw', 'original'
    for name in RECIPES:
        if name == 'original':
            continue
        for mode in (('raw', 'unit', 'joint-unit') if pair else ('raw', 'unit')):
            yield name, mode, f'{name}-{mode}'
        # Deterministic adjacent-channel averaging keeps two 960d R18
        # readouts within budget. The paired R9 readout already uses 1024d.
        if not pair and name in ('flip', 'center84', 'zoom_out'):
            yield name, 'concat', f'{name}-concat'
    if not pair:
        yield 'flip', 'spatial', 'flip-spatial'


def aggregate(parts, mode):
    # parts are [views, images, features] in view-major order.
    if mode == 'concat':
        # Two 960d views -> two 480d blocks (also works for final mean/max/std).
        z = parts.unflatten(-1, (-1, 2)).mean(-1)
        return z.transpose(0, 1).flatten(1)
    if mode == 'unit':
        parts = F.normalize(parts, dim=-1)
    return parts.mean(0)


def aggregate_views(parts, mode):
    if len(parts) == 1:
        return aggregate(parts[0], mode)
    if mode == 'joint-unit':
        # Preserve the relative agreement of each encoder across views.
        joined = combine(parts[0].flatten(0, 1), parts[1].flatten(0, 1), True)
        return joined.unflatten(0, (parts[0].shape[0], -1)).mean(0)
    # Equal unit block norms per image after independent view aggregation.
    return combine(*(aggregate(z, mode) for z in parts), normalized=True)


def align_flip(maps, readout):
    aligned = {}
    for key, value in maps.items():
        original, flipped = value.unflatten(0, (2, -1)).unbind(0)
        aligned[key] = (original + flipped.flip(-1)) * 0.5
    return readout_arrays(aligned, 'resnet18')[readout]


class Submission(nn.Module):
    def __init__(self, models, readout, recipe, mode):
        super().__init__()
        self.encoders = nn.ModuleList(models)
        self.readout = readout
        self.views = RECIPES[recipe]
        self.mode = mode

    def forward(self, images):
        x = torch.cat([view(images, name) for name in self.views], dim=0)
        if self.mode == 'spatial':
            return align_flip(stage_maps(self.encoders[0], x, 'resnet18'), self.readout)
        if len(self.encoders) == 2:
            vectors = [AVGMAX(encoder.spatial(x)) for encoder in self.encoders]
        else:
            vectors = [self.encoders[0](x)]
        return aggregate_views([z.unflatten(0, (len(self.views), -1)) for z in vectors], self.mode)


def extract(models, readout, images):
    pair = len(models) == 2
    views = tuple(dict.fromkeys(name for recipe in RECIPES.values() for name in recipe))
    vectors = {}
    for name in views:
        x = view(images, name)
        if pair:
            if name == 'original':
                continue  # The prior pair sweep cached both raw blocks.
            vectors[name] = torch.stack([AVGMAX(model.spatial(x)) for model in models], dim=1)
        else:
            maps = stage_maps(models[0], x, 'resnet18')
            vectors[name] = readout_arrays(maps, 'resnet18')[readout].unsqueeze(1)
            if name == 'original':
                original_maps = maps
            elif name == 'original_flip':
                joined = {key: torch.cat((original_maps[key], maps[key])) for key in maps}
                vectors['spatial'] = align_flip(joined, readout)
    return vectors


def cached_views(output, archive, partner, ds, ids, models, readout, kind, severity, case):
    path = output / f'views-{case}.npz'
    if not path.exists():
        chunks = {}
        with torch.inference_mode():
            for images in image_batches(ds, ids, kind, severity):
                for name, z in extract(models, readout, images).items():
                    chunks.setdefault(name, []).append(z.cpu().numpy())
        values = {name: np.concatenate(parts) for name, parts in chunks.items()}
        if partner:
            with np.load(archive / f'features-{case}.npz') as old:
                np.testing.assert_array_equal(old['row_ids'], ids)
                values['original'] = old[partner].reshape(len(ids), 2, 512)
        if any(not np.isfinite(z).all() for z in values.values()):
            raise ValueError(f'Non-finite features in {case}')
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, row_ids=ids, **values)
        tmp.replace(path)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['row_ids'], ids)
        return {name: torch.from_numpy(saved[name]) for name in saved.files if name != 'row_ids'}


def evaluate_views(output, archive, partner, ds, models, readout):
    ids, labels, folds = development_index()
    recipes = list(configurations(len(models) == 2))
    conditions = [('clean', None, None)]
    conditions += [(f'{kind}_{level}', kind, severity)
                   for kind, levels in CORRUPTIONS.items()
                   for level, severity in enumerate(levels, start=1)]
    rows, probes = {}, {}
    for case, kind, severity in conditions:
        cached = cached_views(output, archive, partner, ds, ids, models, readout, kind, severity, case)
        for recipe, mode, name in recipes:
            if mode == 'spatial':
                z = cached['spatial'].numpy()
            else:
                selected = torch.stack([cached[k] for k in RECIPES[recipe]], dim=0)
                z = aggregate_views(selected.unbind(2), mode).numpy()
            if z.shape[1] > 1024:
                raise ValueError(f'{name} exceeds 1024 dimensions')
            z = np.pad(z, ((0, 0), (0, 1024 - z.shape[1])))
            if kind is None:
                probes[name] = fit_probes(z, labels, folds)
                rows[name] = dict(recipe=recipe, mode=mode, views=list(RECIPES[recipe]),
                                  loo=float(np.mean(Ridge().fit(z, labels).loo_pred == labels)),
                                  five_fold=score(probes[name], z, labels, folds), corruptions={})
            else:
                rows[name]['corruptions'][case] = dict(severity=severity, **score(probes[name], z, labels, folds))
        print(f'{output.name}: {case} complete', flush=True)
    for row in rows.values():
        row['corruption_mean'] = mean(item['accuracy'] for item in row['corruptions'].values())
    return rows


def load_models(archive, partner):
    plan = json.loads((archive / 'plan.json').read_text())
    backbone = 'resnet9' if partner else 'resnet18'
    specs = [dict(path=plan['checkpoint'], sha256=plan['checkpoint_sha256'])]
    if partner:
        specs.append(plan['partners'][partner])
    for spec in specs:
        if digest(spec['path']) != spec['sha256']:
            raise ValueError(f'Checkpoint changed: {spec["path"]}')
    return [load(dict(checkpoint=spec['path'], backbone=backbone), 'cuda') for spec in specs], specs


def latency(path, images):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    results = {}
    # Warm the small benchmarks and use the evaluator-sized batch once to
    # measure throughput and check that grouping still works at that scale.
    for batch, warmups, repeats in ((1, 2, 10), (32, 1, 3), (256, 0, 1)):
        x = images[:batch].contiguous().numpy()
        reference = sess.run(None, {'image': x[:1]})[0]
        for _ in range(warmups):
            sess.run(None, {'image': x})
        elapsed = []
        for _ in range(repeats):
            start = perf_counter()
            z = sess.run(None, {'image': x})[0]
            elapsed.append((perf_counter() - start) * 1000 / batch)
        assert z.shape == (batch, 1024) and np.isfinite(z).all()
        np.testing.assert_allclose(z[:1], reference, atol=1e-4, rtol=1e-3)
        results[str(batch)] = median(elapsed)
    return results


def shortlist(rows):
    """Keep the robust, five-fold, spatial and two-view leaders for validation."""
    candidates = [(model, name, row) for model, metrics in rows.items() for name, row in metrics.items()]
    robust = max(candidates, key=lambda entry: entry[2]['corruption_mean'])
    clean = max(candidates, key=lambda entry: (entry[2]['five_fold']['accuracy'], entry[2]['loo']))
    spatial = max((entry for entry in candidates if entry[2]['mode'] == 'spatial'),
                  key=lambda entry: entry[2]['corruption_mean'])
    cheap = max((entry for entry in candidates if len(entry[2]['views']) == 2
                 and entry[2]['mode'] != 'spatial'),
                key=lambda entry: entry[2]['corruption_mean'])
    return tuple(dict.fromkeys(entry[:2] for entry in (robust, clean, spatial, cheap)
                               if entry[1] != 'original'))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run through Slurm')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    root = ROOT / 'dec04'
    ds = load_training_data(str(DATA)).select_columns(['image'])
    all_rows, plans = {}, {}
    for model, (archived, readout, partner) in MODELS.items():
        target = output / model
        target.mkdir(exist_ok=True)
        models, specs = load_models(root / archived, partner)
        plan = dict(checkpoints=specs, readout=readout, recipes=RECIPES, crops=CROPS,
                    data_sha256=digest(DATA), folds_sha256=digest(FOLDS), source_sha256=digest(__file__))
        # JSON round-trip normalizes tuples for comparison on safe resume.
        plan = json.loads(json.dumps(plan))
        if (target / 'plan.json').exists() and json.loads((target / 'plan.json').read_text()) != plan:
            raise ValueError(f'Inputs changed for {target}; use a fresh output path')
        atomic_json(target / 'plan.json', plan)
        plans[model] = plan
        all_rows[model] = evaluate_views(target, root / archived, partner, ds, models, readout)
        prior = json.loads((root / archived / 'scores.json').read_text())['readouts'][readout]
        control = all_rows[model]['original']
        np.testing.assert_allclose([control['loo'], control['five_fold']['accuracy'], control['corruption_mean']],
                                   [prior['loo'], prior['five_fold']['accuracy'], prior['corruption_mean']],
                                   atol=1/750 + 1e-8, rtol=0)
        atomic_json(output / 'scores.json', all_rows)
        del models

    ids, _, _ = development_index()
    images = torch.cat([x.cpu() for x in image_batches(ds, ids[:256])])
    exports = dict(host=platform.node(), cpu=platform.processor(), threads=1, controls={}, candidates={})
    for model, (archived, readout, _) in MODELS.items():
        path = root / archived / f'{readout}.onnx'
        record = json.loads(path.with_suffix('.json').read_text())
        if digest(path) != record['sha256']:
            raise ValueError(f'Existing control export changed: {path}')
        exports['controls'][model] = dict(path=str(path), sha256=record['sha256'], bytes=path.stat().st_size,
                                           ms_per_image=latency(path, images))
        atomic_json(output / 'exports.json', exports)
    for model, name in shortlist(all_rows):
        archived, readout, partner = MODELS[model]
        models, _ = load_models(root / archived, partner)
        if not partner:
            models = [MultiReadout(models[0], 'resnet18', readout)]
        row = all_rows[model][name]
        # Spatial mode needs the encoder's stages before applying the readout.
        if not partner and row['mode'] == 'spatial':
            models = [models[0].encoder]
        build = partial(Submission, models, readout, row['recipe'], row['mode'])
        entry = export_candidate(lambda _: build(), name, output / model, plans[model], row)
        entry['ms_per_image'] = latency(Path(entry['path']), images)
        exports['candidates'][f'{model}/{name}'] = entry
        atomic_json(output / 'exports.json', exports)


if __name__ == '__main__':
    main()
