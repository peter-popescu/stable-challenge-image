"""Check control provenance, schedules, transforms and dynamic encoder parity on CPU."""
import json
import os

import torch

from ..sweep import atomic_json
from .config import ARMS, HANDOFF, ROOT, recipe
from .train import Views, build, features, learning_rate, parameter_groups, seed_all


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use Slurm')
    torch.set_num_threads(2)
    base = recipe('control')
    with (HANDOFF/'lejepa-only/log.jsonl').open() as stream:
        log = [json.loads(line) for line in stream]
    gaps = [abs(learning_rate(row['epoch']*29-1, 29, base)-row['lr']) for row in log]
    assert len(gaps) == 400 and max(gaps) < 1e-14
    seed_all(base['seed'])
    control, projector, _ = build(base)
    assert sum(p.numel() for p in control.parameters()) == 4514112
    assert sum(p.numel() for p in projector.parameters()) == 1513728
    groups = parameter_groups(control, .05)
    exempt = {id(p) for p in groups[1]['params']}
    assert id(control.pos_embed) in exempt and id(control.cls_token) in exempt
    x = torch.randint(0, 256, (2, 3, 96, 96), dtype=torch.uint8)
    differences = {}
    for arm in ARMS:
        config = recipe(arm)
        seed_all(config['seed'])
        model, head, _ = build(config)
        torch.testing.assert_close(model.state_dict(), control.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(head.state_dict(), projector.state_dict(), rtol=0, atol=0)
        crops = Views(x, config)[0]
        sizes = [(96, 96)]*config['global_views']+[(48, 48)]*config['local_views']
        assert [tuple(c.shape[1:]) for c in crops] == sizes
        y = torch.stack(crops[:2])
        expected, actual = features(control.eval(), y), features(model.eval(), y)
        torch.testing.assert_close(expected, actual, atol=2e-5, rtol=1e-5)
        differences[arm] = float((expected-actual).detach().abs().max())
        if config['local_views']:
            model.train()
            tokens = model.forward_features(torch.stack(crops[2:]))
            assert tokens.shape == (2, 37, 192)
            tokens[:, 1:, 0].mean().backward()
            assert model.pos_embed.grad[:, 1:].norm() > 0
        assert sum(config[key] for key in ('global_views', 'local_views'))*config['batch_size'] == 512
    result = dict(status='passed', job=os.environ['SLURM_JOB_ID'], control_lr_max_abs=max(gaps),
                  parity_max_abs=differences, local_position_gradient=True)
    atomic_json(ROOT/'cpu-preflight.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
