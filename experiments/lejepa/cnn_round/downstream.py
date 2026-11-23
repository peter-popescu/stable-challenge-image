"""Run existing challenge, external, dense and export checks for a CNN or handoff ViT."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from ..downstream import segmentation
from ..downstream.common import identity, load
from ..next_round.storage_guard import require_free_space
from ..sweep import atomic_json, digest
from ..vit_locale import downstream as suite
from ..vit_locale.preflight import check_export
from .handoff import DOMAINS, HANDOFF, manifest, parity
from .train import ROOT


def evaluation_spec(name, shared):
    if shared:
        entries = {entry['run']: entry for entry in manifest()['runs']}
        path = HANDOFF/name/'encoder.pt'
        entry = entries[name]
        for file, sha in entry['files'].items():
            if digest(path.parent/file) != sha:
                raise ValueError(f'Handoff checksum mismatch for {name}/{file}')
        spec = dict(name=name, backbone='vit-tiny-p8', seed=entry['seed'], checkpoint=str(path),
                    loader='experiments.lejepa.cnn_round.handoff:load_encoder',
                    spatial_adapter='experiments.lejepa.vit_locale.downstream:vit_maps',
                    layer_info={layer: dict(stride=8, center=4., rf=8) for layer in ('mid', 'final')})
        return spec, ('gap', 'cls', 'avgmaxstd'), ('gap', 'cls', 'avgmaxstd')
    folder = ROOT/name
    progress = json.loads((folder/'progress.json').read_text())
    config = json.loads((folder/'config.json').read_text())
    if progress['phase'] != 'complete' or progress['epoch'] != config['epochs']:
        raise ValueError('Training endpoint did not complete')
    checkpoint = folder/f"epoch{config['epochs']}"/'encoder.ckpt'
    backbone = config.get('backbone', 'resnet9')
    native = 'gap' if backbone == 'resnet18' else 'max2'
    return dict(name=name, backbone=backbone, checkpoint=str(checkpoint), seed=config['seed']), (
        native, 'avgmax', 'avgmaxstd'), (native, 'avgmaxstd', 'all_means')


class ExportReadout(nn.Module):
    def __init__(self, encoder, spec, kind):
        super().__init__()
        self.encoder, self.spec, self.kind = encoder, spec, kind

    def forward(self, x):
        return suite.pooled(self.encoder, x, self.spec, (self.kind,))[self.kind]


def exports(model, spec, kinds, output):
    for kind in kinds:
        path = output/f'{kind}.onnx'
        result = check_export(ExportReadout(model, spec, kind), path)
        with path.with_suffix('.official.log').open('w') as log:
            subprocess.run([sys.executable, '-m', 'experiments.lejepa.next_round.frozen_validate',
                            str(path)], stdout=log, stderr=subprocess.STDOUT, check=True)
        atomic_json(path.with_suffix('.json'), dict(result, official_checks=True, **identity(spec)))


def domain_results(output, kinds):
    result = {}
    for kind in kinds:
        with np.load(output/'conditions'/kind/'predictions.npz') as data:
            labels = data['labels']
            result[kind] = {}
            for name, classes in DOMAINS.items():
                rows = np.isin(labels, classes)
                result[kind][name] = dict(rows=int(rows.sum()),
                    five_fold=float((data['pred'][rows] == labels[rows]).mean()),
                    loo=float((data['loo'][rows] == labels[rows]).mean()))
    atomic_json(output/'domains.json', result)


def handoff_global(spec, kinds, output):
    from training_data import load_training_data
    from ..downstream.common import normalize, rgb_images
    from ..next_round import frozen
    from ..vit_locale.class_disjoint import development_index
    from .train import DATA, FOLDS

    with (output/'global.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = dict(**identity(spec), data_sha256=digest(DATA), folds_sha256=digest(FOLDS),
                    kinds=list(kinds))
        marker = output/'global.json'
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved['plan'] != plan or saved['features_sha256'] != digest(output/'embeddings.npz'):
                raise ValueError('Handoff global cache changed')
            return
        model = load(spec, 'cpu')
        parity(model, spec, output/'parity.json')
        ds = load_training_data(str(DATA))
        ids, labels, folds = development_index()
        values = {kind: [] for kind in kinds}
        with torch.inference_mode():
            for ids_batch in np.array_split(ids, 24):
                x = normalize(rgb_images(ds, ids_batch))
                for kind, z in model.pooled(x, kinds).items():
                    values[kind].append(z.numpy())
        features = {kind: np.concatenate(batches) for kind, batches in values.items()}
        np.savez(output/'embeddings.tmp.npz', row_ids=ids, **features)
        (output/'embeddings.tmp.npz').replace(output/'embeddings.npz')
        for kind, z in features.items():
            frozen.evaluate_one(kind, z, labels, ids, folds, ds, output)
        suite.geometry(features[kinds[0]], labels, output)
        domain_results(output, kinds)
        atomic_json(marker, dict(plan=plan, features_sha256=digest(output/'embeddings.npz')))


def run(name, shared, global_only=False):
    spec, kinds, external_kinds = evaluation_spec(name, shared)
    root = ROOT/('patrick' if shared else 'downstream')
    output = root/name
    require_free_space(output)
    output.mkdir(parents=True, exist_ok=True)
    record = identity(spec)
    provenance = output/'encoder.json'
    if provenance.exists() and json.loads(provenance.read_text()) != record:
        raise ValueError('Checkpoint identity changed for existing evaluation')
    atomic_json(provenance, record)
    if shared:
        handoff_global(spec, kinds, output)
    if global_only:
        return
    model = load(spec, 'cuda')
    def challenge():
        suite.challenge(model, spec, output, kinds=kinds, evaluate_global=not shared)
        if not shared:
            domain_results(output, kinds)
    phases = [('challenge', challenge)]
    if not shared:
        phases.append(('exports', lambda: exports(model, spec, (kinds[0], 'avgmaxstd'), output)))
    phases.extend([('pet', lambda: segmentation.run(spec, output_root=root/'pet')),
                   *((task, lambda task=task: suite.external(model, spec, task, output/task,
                                                               kinds=external_kinds))
                     for task in ('dtd', 'cifar100', 'clevr'))])
    status_path = output/'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for phase, operation in phases:
        if status.get(phase, {}).get('status') == 'complete':
            continue
        start = time.monotonic()
        try:
            operation()
        except Exception as error:
            import traceback
            traceback.print_exc()
            status[phase] = dict(status='failed', error=repr(error), seconds=time.monotonic()-start)
        else:
            status[phase] = dict(status='complete', seconds=time.monotonic()-start)
        atomic_json(status_path, status)
        model.to('cuda')
    if any(row['status'] != 'complete' for row in status.values()):
        raise RuntimeError(f'One or more {name} evaluations failed: {status_path}')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('names', nargs='+')
    parser.add_argument('--handoff', action='store_true')
    parser.add_argument('--global-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run evaluation in a Slurm allocation')
    if args.global_only and not args.handoff:
        parser.error('--global-only requires --handoff')
    torch.set_num_threads(4)
    failures = []
    for name in args.names:
        try:
            run(name, args.handoff, args.global_only)
        except Exception:
            import traceback
            traceback.print_exc()
            failures.append(name)
    if failures:
        raise RuntimeError(f'Incomplete evaluations: {failures}')


if __name__ == '__main__':
    main()
