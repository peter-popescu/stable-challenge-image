"""Train to selected milestones with one fixed 200-epoch schedule."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from ..sweep import atomic_json, digest
from ..next_round.storage_guard import require_free_space

MILESTONES = (25, 50, 100, 150, 200)


def execute(module, *args):
    subprocess.run([sys.executable, '-u', '-m', module, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--folds', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    import torch
    from .preflight import source_hashes

    run = args.output
    preflight = json.loads((run / 'preflight.json').read_text())
    assert preflight['status'] == 'passed'
    assert preflight['config'] == json.loads(args.config.read_text())
    assert preflight['data_sha256'] == digest(args.data)
    assert preflight['source_hashes'] == source_hashes()
    plan_path = run / 'plan.json'
    plan = dict(config_sha256=digest(args.config), preflight_sha256=digest(run / 'preflight.json'),
                data_sha256=preflight['data_sha256'], folds_sha256=digest(args.folds))
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Run provenance differs from its existing plan')
    atomic_json(plan_path, plan)
    last = run / 'checkpoints/last.ckpt'
    progress = run / 'progress.json'
    for epoch in MILESTONES:
        require_free_space(run)
        completed = torch.load(last, map_location='cpu', weights_only=False)['epoch'] + 1 if last.exists() else 0
        out = run / f'epoch{epoch}'
        compact = out / 'encoder.ckpt'
        if completed < epoch:
            atomic_json(progress, dict(phase='training', target=epoch, job=os.environ['SLURM_JOB_ID']))
            resume = ['--resume', last] if last.exists() else []
            execute('experiments.lejepa.main', '--config', args.config, '--data', args.data,
                    '--output', run, '--stop-after-epochs', epoch, *resume)
        if not compact.exists():
            checkpoint = torch.load(last, map_location='cpu', weights_only=False)
            assert checkpoint['epoch'] + 1 == epoch
            out.mkdir(parents=True, exist_ok=True)
            archive = {k: checkpoint[k] for k in ('epoch', 'hyper_parameters')}
            archive['state_dict'] = {k: v for k, v in checkpoint['state_dict'].items()
                                     if k.startswith('method.backbone.')}
            archive['resume_checkpoint_sha256'] = digest(last)
            temporary = compact.with_suffix('.tmp')
            torch.save(archive, temporary)
            temporary.replace(compact)
            del checkpoint, archive
        if not (out / 'validation/results.json').exists():
            atomic_json(progress, dict(phase='evaluating', target=epoch, job=os.environ['SLURM_JOB_ID']))
            execute('experiments.lejepa.checkpoint_eval', '--checkpoint', compact, '--expected-epoch', epoch,
                    '--data', args.data, '--folds', args.folds, '--output', out)
    atomic_json(progress, dict(phase='training_complete', target=MILESTONES[-1], job=os.environ['SLURM_JOB_ID']))


if __name__ == '__main__':
    main()
