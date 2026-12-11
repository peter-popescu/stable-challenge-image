"""Check that the clean GAP and multiscale archives contain the same encoder."""
import argparse
import json
from pathlib import Path

import torch

from experiments.lejepa.sweep import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base = args.repo / 'experiment_outputs/next-round'
    folder = base / 'training/resnet18-tuned-400'
    provenance = json.loads((folder / 'epoch400/provenance.json').read_text())
    manifest = json.loads((base / 'final-frozen/exports/manifest.json').read_text())
    last_two = next(x for x in manifest if x['name'] == 'resnet18-tuned-400-seed42__last_two_avgmax')
    paths = {'gap': args.repo / provenance['checkpoint'], 'last_two_avgmax': args.repo / last_two['checkpoint']}
    archived = {'gap': provenance['checkpoint_sha256'], 'last_two_avgmax': last_two['checkpoint_sha256']}
    encoders = {}
    steps = {}
    for name, path in paths.items():
        assert digest(path) == archived[name], path
        artifact = torch.load(path, map_location='cpu', weights_only=True)
        encoders[name] = {k: v for k, v in artifact['state_dict'].items() if k.startswith('method.backbone.')}
        steps[name] = int(artifact['global_step'])
    a, b = encoders.values()
    assert a and a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a), 'Backbone values differ'
    assert set(steps.values()) == {23200}
    args.output.write_text(json.dumps({'checkpoint_sha256': archived, 'global_steps': steps,
                                      'identical_backbone_state_entries': len(a)}, indent=2) + '\n')


if __name__ == '__main__':
    main()
