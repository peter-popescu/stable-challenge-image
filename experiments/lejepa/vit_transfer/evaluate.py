"""Common ViT endpoint evaluation and compliant ONNX candidates."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from ..sweep import atomic_json, digest
from .config import LONG_ARM, LONG_ENDPOINTS, MILESTONES, READOUTS, ROOT


def validate_export(model, path):
    from ..vit_locale.preflight import check_export

    metrics = check_export(model, path)
    with path.with_suffix('.official.log').open('w') as stream:
        subprocess.run([sys.executable, '-m', 'experiments.lejepa.next_round.frozen_validate', str(path)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    atomic_json(path.with_suffix('.json'), dict(metrics, official_checks=True))


def load_encoder(spec):
    import torch
    from ..vit_locale.vit import TinyViT
    path = spec['checkpoint']
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['completed_epochs'] != spec.get('completed_epochs', MILESTONES[-1]):
        raise ValueError(f'Unexpected completed epoch in {path}')
    model = TinyViT()
    model.load_state_dict(state['state_dict'], strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('name')
    parser.add_argument('--epoch', type=int)
    args = parser.parse_args()
    if args.name == LONG_ARM and args.epoch not in LONG_ENDPOINTS:
        parser.error(f'{LONG_ARM} needs --epoch from {LONG_ENDPOINTS}')
    if args.name != LONG_ARM and args.epoch is not None:
        parser.error(f'--epoch is only supported for {LONG_ARM}')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use Slurm')
    import torch
    from ..cnn_round.downstream import ExportReadout, domain_results
    from ..downstream import segmentation
    from ..downstream.common import identity, load
    from ..next_round.storage_guard import require_free_space
    from ..vit_locale import downstream as suite

    name = args.name
    epoch = args.epoch or MILESTONES[-1]
    checkpoint = ROOT/name/f'epoch{epoch}'/'encoder.pt'
    if args.epoch is not None:
        name = f'{name}-epoch{epoch}'
    spec = dict(name=name, backbone='vit-tiny-p8', checkpoint=str(checkpoint), seed=0,
                loader='experiments.lejepa.vit_transfer.evaluate:load_encoder',
                spatial_adapter='experiments.lejepa.vit_locale.downstream:vit_maps',
                layer_info={layer: dict(stride=8, center=4., rf=8) for layer in ('mid', 'final')})
    if args.epoch is not None:
        spec['completed_epochs'] = epoch
    out = ROOT/'downstream'/name
    require_free_space(out)
    out.mkdir(parents=True, exist_ok=True)
    provenance = out/'encoder.json'
    record = identity(spec)
    if provenance.exists() and json.loads(provenance.read_text()) != record:
        raise ValueError('Encoder changed')
    atomic_json(provenance, record)
    torch.set_num_threads(4)
    model = load(spec, 'cuda')
    status_path = out/'status.json'
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    def challenge():
        suite.challenge(model, spec, out, kinds=READOUTS)
        domain_results(out, READOUTS)
    def exports():
        # Native and best fixed-fold readout, chosen before the external probes.
        def score(kind):
            result = json.loads((out/'conditions'/kind/'results.json').read_text())
            return result['semantic']['classification']['accuracy']
        best = max(READOUTS, key=score)
        for kind in dict.fromkeys(('gap', best)):
            validate_export(ExportReadout(model, spec, kind), out/f'{kind}.onnx')
    phases = [('challenge', challenge), ('exports', exports),
              ('pet', lambda: segmentation.run(spec, output_root=ROOT/'downstream/pet')),
              *((task, lambda task=task: suite.external(model, spec, task, out/task,
                                                       kinds=('gap', 'avgmaxstd', 'block_means')))
                     for task in ('dtd', 'cifar100', 'clevr'))]
    for name, run in phases:
        if statuses.get(name, {}).get('status') == 'complete':
            continue
        try:
            run()
        except Exception as error:
            import traceback
            traceback.print_exc()
            statuses[name] = dict(status='failed', error=repr(error))
        else:
            statuses[name] = dict(status='complete')
        atomic_json(status_path, statuses)
        model.to('cuda')
    if any(result['status'] != 'complete' for result in statuses.values()):
        raise RuntimeError('An endpoint phase failed')


if __name__ == '__main__':
    main()
