"""Evaluate and export deadline candidates on the fixed local challenge protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import Ridge
from training_data import load_training_data
from ..downstream.common import load
from ..error_analysis import classification_summary
from ..export import export_encoder
from ..next_round.frozen_readouts import readout_arrays, stage_maps
from ..pooling_study import cases
from ..readouts import SpatialReadout
from ..sweep import atomic_json, digest
from ..vit_locale.class_disjoint import DATA, FOLDS, development_index
from .evaluate import CORRUPTIONS, image_batches

ROOT = Path('/nbu/people/ppopescu/stable-challenge-image-next-round')
BASE = ROOT / 'resnet18-degradation-400'
BASE_CHECKPOINT = BASE / 'checkpoints/retained-epoch-399-step-23200.ckpt'
BASE_HASH = 'b1f77e1ea48295b8c7f6684f02d24d49dfb183d576c54de166974a6a9602e7d0'
STATS = SpatialReadout('avgmaxstd')
AVGMAX = SpatialReadout('avgmax')
COARSE = SpatialReadout('avg2')


def rich(maps):
    return torch.cat([STATS(x) for x in maps.values()], dim=1)


def pool(maps, backbone, kinds, pca):
    values = {}
    basic = [k for k in kinds if k not in ('spatial2', 'pca384')]
    if basic:
        shared = readout_arrays(maps, backbone)
        values.update((kind, shared[kind]) for kind in basic)
    if 'spatial2' in kinds:
        values['spatial2'] = COARSE(maps['stage4']).reshape(maps['stage4'].shape[0], -1, 2, 4).mean(2).flatten(1)
    if 'pca384' in kinds:
        center, components = pca
        values['pca384'] = (rich(maps) - center) @ components.T
    return values


class Single(nn.Module):
    def __init__(self, model, backbone, kind, pca):
        super().__init__()
        self.model, self.backbone, self.kind = model, backbone, kind
        if pca is not None:
            self.register_buffer('center', pca[0])
            self.register_buffer('components', pca[1])
        else:
            self.center = self.components = None

    def forward(self, x):
        return pool(stage_maps(self.model, x, self.backbone), self.backbone, (self.kind,),
                    (self.center, self.components))[self.kind]


class Paired(nn.Module):
    def __init__(self, degraded, partner, normalized):
        super().__init__()
        self.degraded, self.partner, self.normalized = degraded, partner, normalized

    def forward(self, x):
        return combine(AVGMAX(self.degraded.spatial(x)), AVGMAX(self.partner.spatial(x)), self.normalized)


def combine(a, b, normalized):
    if normalized:
        a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    return torch.cat((a, b), dim=1)


def fit_pca(model, ds, output):
    from sklearn.decomposition import PCA

    # Exclude the official labeled development rows. PCA reads only image pixels.
    if len(ds) != 7500:
        raise ValueError('Expected the 7,500 original training images')
    development_ids, _, _ = development_index()
    fit_ids = np.setdiff1d(np.arange(len(ds)), development_ids, assume_unique=True)
    if len(fit_ids) != 6750:
        raise ValueError('Expected 6,750 unlabeled training rows')
    path = output / 'pca384.npz'
    if not path.exists():
        with torch.inference_mode():
            raw = torch.cat([rich(stage_maps(model, x, 'resnet18')).cpu()
                             for x in image_batches(ds, fit_ids)]).numpy()
        pca = PCA(n_components=384, svd_solver='randomized', random_state=42).fit(raw)
        np.savez(path.with_suffix('.tmp.npz'), center=pca.mean_, components=pca.components_,
                 fit_row_ids=fit_ids, explained_variance_ratio=pca.explained_variance_ratio_)
        path.with_suffix('.tmp.npz').replace(path)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['fit_row_ids'], fit_ids)
        return tuple(torch.from_numpy(saved[key]).float().cuda() for key in ('center', 'components'))


def select_exports(rows):
    clean = max(rows, key=lambda k: rows[k]['loo'])
    robust = max(rows, key=lambda k: rows[k]['corruption_mean'])
    return tuple(dict.fromkeys((robust, clean)))


def export_candidate(build, name, output, plan, row):
    path = output / f'{name}.onnx'
    sidecar = path.with_suffix('.json')
    if sidecar.exists():
        saved = json.loads(sidecar.read_text())
        if saved['plan'] != plan or saved['sha256'] != digest(path):
            raise ValueError(f'Export provenance changed: {path}')
        return saved
    export_encoder(build(name), path, exact_width=True)
    with path.with_suffix('.official.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'experiments.lejepa.next_round.frozen_validate', str(path)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    result = dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size,
                  official_checks=True, parity_batches=[1, 3, 4], plan=plan, scores=row)
    atomic_json(sidecar, result)
    return result


def score(probes, features, labels, folds):
    predicted = np.empty_like(labels)
    for i, ridge in enumerate(probes):
        held_out = folds == i
        predicted[held_out] = ridge.predict(features[held_out])
    summary, _ = classification_summary(labels, predicted)
    return {k: summary[k] for k in ('accuracy', 'macro_accuracy')}


def fit_probes(features, labels, folds):
    return [Ridge().fit(features[folds != i], labels[folds != i]) for i in range(5)]


def evaluate(output, ds, calculate, reuse):
    ids, labels, folds = development_index()
    clean = features(output, ds, ids, calculate, reuse, 'clean')
    rows, probes = {}, {}
    for name, z in clean.items():
        probes[name] = fit_probes(z, labels, folds)
        official = Ridge().fit(z, labels)
        rows[name] = dict(loo=float(np.mean(official.loo_pred == labels)),
                          dimensions=int(np.count_nonzero(np.any(z, axis=0))),
                          five_fold=score(probes[name], z, labels, folds), corruptions={})
    for kind, levels in CORRUPTIONS.items():
        for level, severity in enumerate(levels, start=1):
            case = f'{kind}_{level}'
            for name, z in features(output, ds, ids, calculate, reuse, case, kind, severity).items():
                rows[name]['corruptions'][case] = dict(severity=severity, **score(probes[name], z, labels, folds))
    for row in rows.values():
        row['corruption_mean'] = mean(v['accuracy'] for v in row['corruptions'].values())
    return rows


def features(output, ds, ids, calculate, reuse, case, kind=None, severity=None):
    path = output / f'features-{case}.npz'
    if not path.exists():
        prior = reuse / path.name if reuse is not None else None
        cached = None
        if prior is not None and prior.is_file():
            with np.load(prior) as stored:
                np.testing.assert_array_equal(stored['row_ids'], ids)
                # avgmaxstd stores the 256 means, 256 maxima, then stds.
                cached = torch.from_numpy(stored['avgmaxstd'][:, :512]).cuda().split(32)
        batches = {}
        with torch.inference_mode():
            for i, x in enumerate(image_batches(ds, ids, kind, severity)):
                for name, z in calculate(x, cached[i] if cached is not None else None).items():
                    batches.setdefault(name, []).append(z.cpu().numpy())
        values = {}
        for name, chunks in batches.items():
            raw = np.concatenate(chunks)
            if not np.isfinite(raw).all() or raw.shape[1] > 1024:
                raise ValueError(f'Invalid features for {name}')
            values[name] = np.pad(raw, ((0, 0), (0, 1024 - raw.shape[1])))
        np.savez(path.with_suffix('.tmp.npz'), row_ids=ids, **values)
        path.with_suffix('.tmp.npz').replace(path)
    with np.load(path) as stored:
        np.testing.assert_array_equal(stored['row_ids'], ids)
        return {name: stored[name] for name in stored.files if name != 'row_ids'}


def baseline_scores():
    previous = BASE / 'evaluation/degradation'
    archive = json.loads((previous / 'corruption.json').read_text())
    if (archive['checkpoint_sha256'], archive['data_sha256'], archive['folds_sha256']) != (
            BASE_HASH, digest(DATA), digest(FOLDS)):
        raise ValueError('Historical evaluation used different inputs')
    rows = {}
    for kind, saved in archive['readouts'].items():
        clean = json.loads((previous / 'conditions' / kind / 'results.json').read_text())
        rows[kind] = dict(loo=clean['semantic']['classification']['official_local_loo_accuracy'],
                          dimensions=clean['dimensions'], five_fold=saved['clean_to_clean'],
                          corruption_mean=saved['corruption_mean_accuracy']['clean_to_corrupted'],
                          corruptions={name: dict(severity=row['severity'], **row['clean_to_corrupted'])
                                       for name, row in saved['corruptions'].items()})
    return rows


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('mode', choices=('baseline', 'pca', 'r18', 'r9', 'ensemble'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=BASE_CHECKPOINT)
    parser.add_argument('--reuse-r9-features', type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run through Slurm')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    args.output.mkdir(parents=True, exist_ok=True)
    backbone = 'resnet9' if args.mode in ('r9', 'ensemble') else 'resnet18'
    spec = dict(checkpoint=str(args.checkpoint), backbone=backbone)
    checkpoint_hash = digest(args.checkpoint)
    partners = {}
    if args.mode == 'ensemble':
        names = {'tuned-200-seed42', 'tuned-400-seed43', 'jitter-200-seed42'}
        partners = {row['name']: row['checkpoint'] for row in cases() if row['name'] in names}
    plan = dict(mode=args.mode, checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_hash,
                data_sha256=digest(DATA), folds_sha256=digest(FOLDS),
                partners={k: dict(path=v, sha256=digest(v)) for k, v in partners.items()},
                source_sha256=digest(__file__))
    reuse = args.reuse_r9_features
    if args.mode == 'ensemble' and reuse is None:
        training_name = args.checkpoint.parent.parent.name
        reuse = args.output.parent / f'eval-{training_name}'
    if reuse is not None and (reuse / 'plan.json').is_file():
        saved = json.loads((reuse / 'plan.json').read_text())
        shared_keys = ('checkpoint_sha256', 'data_sha256', 'folds_sha256', 'source_sha256')
        if args.mode != 'ensemble' or saved['mode'] != 'r9' or any(saved[k] != plan[k] for k in shared_keys):
            raise ValueError('Incompatible degraded R9 feature cache')
        plan['reuse'] = str(reuse)
    else:
        reuse = None
    plan_path = args.output / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Candidate inputs changed; use a new output directory')
    atomic_json(plan_path, plan)
    ds = load_training_data(str(DATA)).select_columns(['image'])
    model = load(spec, 'cuda')
    previous = {}
    if args.mode == 'ensemble':
        partner_models = {name: load(dict(checkpoint=path), 'cuda') for name, path in partners.items()}

        def calculate(x, cached):
            a = AVGMAX(model.spatial(x)) if cached is None else cached
            values = {}
            for name, partner in partner_models.items():
                b = AVGMAX(partner.spatial(x))
                values[name] = combine(a, b, False)
                values[name + '-unit'] = combine(a, b, True)
            return values

        def build(name):
            return Paired(model.cpu(), partner_models[name.removesuffix('-unit')].cpu(), name.endswith('-unit'))
    else:
        if args.mode in ('baseline', 'pca'):
            if checkpoint_hash != BASE_HASH:
                raise ValueError('Expected the pinned baseline checkpoint')
            previous = baseline_scores()
            pca = fit_pca(model, ds, args.output)
            kinds = ('last_two_avgmax', 'spatial2', 'pca384') if args.mode == 'baseline' else ('pca384',)
        else:
            pca = None
            kinds = ('gap', 'avgmaxstd', 'all_means', 'last_two_avgmax')

        def calculate(x, _cached):
            return pool(stage_maps(model, x, backbone), backbone, kinds, pca)

        def build(name):
            factors = tuple(v.cpu() for v in pca) if name == 'pca384' else None
            return Single(model.cpu(), backbone, name, factors)

    rows = evaluate(args.output, ds, calculate, reuse)
    atomic_json(args.output / 'scores.json', dict(plan=plan, readouts={**previous, **rows}))
    export_names = select_exports(rows)
    if args.mode in ('baseline', 'pca'):
        # Retain spatial/PCA transfer hypotheses alongside the clean and robustness leaders.
        export_names = tuple(rows)
    elif args.mode in ('r18', 'r9'):
        export_names = tuple(dict.fromkeys((*export_names, 'gap')))
    elif args.mode == 'ensemble':
        export_names = tuple(max((name, name + '-unit'), key=lambda k: rows[k]['corruption_mean'])
                             for name in partners)
    exports = {}
    for name in export_names:
        exports[name] = export_candidate(build, name, args.output, plan, rows[name])
        atomic_json(args.output / 'exports.json', exports)


if __name__ == '__main__':
    main()
