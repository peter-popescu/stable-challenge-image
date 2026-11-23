"""Preflight and train one CNN arm, preserving the planned learning-rate horizon."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from ..sweep import atomic_json, digest
from ..next_round.storage_guard import require_free_space

ROOT = Path('/nbu/people/ppopescu/stable-challenge-image-next-round/cnn-round')
DATA = Path('data/train.parquet')
FOLDS = Path('experiment_outputs/validation/stratified-5fold-seed42.json')


def execute(module, *args):
    subprocess.run([sys.executable, '-u', '-m', module, *map(str, args)], check=True)


def preflight(config, output, resolved=None):
    import torch
    from torch.utils.data import DataLoader
    from ..data import Views
    from ..export import export_encoder
    from ..main import Experiment
    from ..model import make_encoder

    resolved = resolved or {}
    config = dict(config, batch_size=resolved.get('batch_size', config['batch_size']))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    data = Views(str(DATA), config)
    batch_size = config['batch_size']
    batches = iter(DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True))
    has_reconstruction = config.get('reconstruction_weight') == 'preflight'
    previous_weight = resolved.get('reconstruction_weight')
    c = dict(config, reconstruction_weight=previous_weight or 0.1) if has_reconstruction else config.copy()
    model = Experiment(c).cuda().train()
    # The test uses the same real augmented batches and optimizer as training.
    opt = model.configure_optimizers()[0][0]
    timings, records = [], []
    torch.cuda.reset_peak_memory_stats()
    for step in range(6):
        t0 = time.perf_counter()
        batch = {kind: [x.cuda() for x in views] for kind, views in next(batches).items()}
        opt.zero_grad(set_to_none=True)
        result = model.method(global_views=batch['global'], local_views=batch['local'])
        loss = result.loss
        record = dict(lejepa=float(loss.detach()), invariance=float(result.inv_loss.detach()),
                      sigreg=float(result.sigreg_loss.detach()))
        if has_reconstruction:

            backbone = model.method.backbone
            if step == 0:
                torch.manual_seed(config['seed'])
                base = {k: v for k, v in c.items() if k != 'reconstruction_weight'}
                reference = Experiment(base).cuda().train()
                torch.manual_seed(config['seed'])
                disabled = Experiment(dict(base, reconstruction_weight=0)).cuda().train()
                assert reference.state_dict().keys() == disabled.state_dict().keys()
                for key, value in reference.state_dict().items():
                    torch.testing.assert_close(value, disabled.state_dict()[key], rtol=0, atol=0)
                small = {kind: [x[:4] for x in views] for kind, views in batch.items()}
                a = reference.method(global_views=small['global'], local_views=small['local']).loss
                b = disabled.method(global_views=small['global'], local_views=small['local']).loss
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                a.backward()
                b.backward()
                for pa, pb in zip(reference.parameters(), disabled.parameters()):
                    torch.testing.assert_close(pa.grad, pb.grad, rtol=0, atol=0)
                del a, b, reference, disabled
            unmasked = {key: value.clone() for key, value in backbone.named_buffers()}
            masked = {key: value.clone() for key, value in model.reconstruction.named_buffers()}
            reconstruction = model.reconstruction(backbone, batch['global'])
            assert all(torch.equal(unmasked[key], value) for key, value in backbone.named_buffers())
            assert any(not torch.equal(masked[key], value) for key, value in model.reconstruction.named_buffers())
            if step < 3:
                parameters = tuple(backbone.parameters())
                def norm(value):
                    grads = torch.autograd.grad(value, parameters, retain_graph=True)
                    return float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])))
                record.update(lejepa_encoder_grad=norm(loss), reconstruction_encoder_grad=norm(reconstruction))
                assert 0 < record['lejepa_encoder_grad'] < float('inf')
                assert 0 < record['reconstruction_encoder_grad'] < float('inf')
                ratios = [r['lejepa_encoder_grad']/r['reconstruction_encoder_grad']
                          for r in [*records, record]]
                # Aim for one-quarter of the initial encoder gradient norm, with a conservative cap.
                if previous_weight is None:
                    c['reconstruction_weight'] = min(0.3, max(0.01, round(0.25*statistics.median(ratios), 3)))
            record['reconstruction'] = float(reconstruction.detach())
            record['weight'] = c['reconstruction_weight']
            loss = loss + c['reconstruction_weight'] * reconstruction
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert next(model.method.backbone.parameters()).grad.norm() > 0
        if has_reconstruction:
            assert model.reconstruction.head.weight.grad.norm() > 0
        opt.step()
        torch.cuda.synchronize()
        timings.append(time.perf_counter()-t0)
        records.append(record)
        print(f'preflight step {step + 1}: {record}, {timings[-1]:.3f}s', flush=True)
        del result, loss, gradients
    peak = torch.cuda.max_memory_allocated()
    memory = torch.cuda.get_device_properties(0).total_memory
    if peak > 0.9 * memory:
        raise torch.cuda.OutOfMemoryError('Preflight peak exceeds 90% of available GPU memory')
    encoder = make_encoder(c)
    encoder.load_state_dict(model.method.backbone.state_dict(), strict=True)
    candidate = output/'preflight.onnx'
    export_encoder(encoder, candidate, exact_width=True)
    with (output/'preflight-validator.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'experiments.lejepa.next_round.frozen_validate',
                        str(candidate)], check=True, stdout=log, stderr=subprocess.STDOUT)
    return dict(status='passed', job=os.environ['SLURM_JOB_ID'], config=c, data_sha256=digest(DATA),
                precision='32-true', gpu=torch.cuda.get_device_name(), peak_allocated_bytes=peak,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), total_gpu_bytes=memory,
                updates_per_epoch=len(data)//batch_size, projected_samples=batch_size*(c['global_views']+c['local_views']),
                median_real_step_seconds=statistics.median(timings[3:]), steps=records,
                disabled_reconstruction_exact_parity=True if has_reconstruction else None,
                onnx_bytes=candidate.stat().st_size, onnx_sha256=digest(candidate))


def milestone(checkpoint, output):
    import numpy as np
    import torch
    from training_data import load_training_data
    from ..model import load_encoder
    from ..cross_validate import probe_embeddings
    from ..downstream.common import normalize, rgb_images
    from ..vit_locale.class_disjoint import development_index

    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_encoder(checkpoint).to(device)
    ds = load_training_data(str(DATA))
    ids, labels, folds = development_index()
    features = []
    with torch.inference_mode():
        for ids_batch in np.array_split(ids, 24):
            features.append(model(normalize(rgb_images(ds, ids_batch).to(device))).cpu().numpy())
    metrics, fold_results, *_ = probe_embeddings(np.concatenate(features), labels, folds)
    atomic_json(output, dict(checkpoint_sha256=digest(checkpoint), metrics=metrics, folds=fold_results))


def make_plan(config):
    base = Path(__file__).resolve().parents[1]
    source = [base/'cnn_round'/name for name in ('objective.py', 'train.py')]
    source += [base/name for name in ('main.py', 'model.py', 'data.py', 'augmentation_policy.py',
                                      'readouts.py', 'resnet18.py', 'resources.py', 'export.py')]
    return dict(config_sha256=digest(config), data_sha256=digest(DATA), folds_sha256=digest(FOLDS),
                sources={str(path): digest(path) for path in source})


def completed_epochs(state, config, updates_per_epoch):
    if state['hyper_parameters']['config'] != config:
        raise ValueError('Checkpoint configuration differs from the resolved recipe')
    # Lightning increments processed before the epoch-end callback. Its top-level
    # epoch can be zero-based there or the completed count after fit ends.
    completed = state['loops']['fit_loop']['epoch_progress']['current']['processed']
    if state['global_step'] != completed * updates_per_epoch or state['epoch'] not in (completed-1, completed):
        raise ValueError('Checkpoint does not correspond to a complete epoch')
    return completed


def run(name, stop, preflight_only=False):
    import torch

    output = ROOT/name
    require_free_space(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = Path(__file__).with_name(name+'.json')
        plan = make_plan(config)
        if (output/'plan.json').exists() and json.loads((output/'plan.json').read_text()) != plan:
            raise ValueError('Training inputs changed between allocations')
        atomic_json(output/'plan.json', plan)
        preflight_path = output/'preflight.json'
        existing = json.loads(preflight_path.read_text()) if preflight_path.exists() else {}
        last = output/'checkpoints/last.ckpt'
        ready = existing.get('status') == 'passed'
        state = torch.load(last, map_location='cpu', weights_only=False) if last.exists() else None
        completed = completed_epochs(state, existing['config'], existing['updates_per_epoch']) if state else 0
        needs_training = not ready or completed < (stop or existing['config']['epochs'])
        if needs_training or preflight_only:
            if not torch.cuda.is_available():
                raise ValueError('Training or a new preflight requires a GPU allocation')
            ready = ready and existing['gpu'] == torch.cuda.get_device_name()
        if not ready:
            recipe = json.loads(config.read_text())
            effective_path = output/'config.json'
            resolved = json.loads(effective_path.read_text()) if effective_path.exists() else None
            try:
                try:
                    report = preflight(recipe, output, resolved)
                except torch.cuda.OutOfMemoryError as error:
                    if name != 'resnet9-full-resolution-200' or resolved is not None:
                        raise
                    memory_failure = str(error)
                else:
                    memory_failure = None
                if memory_failure is not None:
                    torch.cuda.empty_cache()
                    report = preflight(dict(recipe, batch_size=128), output)
                    report['batch_size_256_failure'] = memory_failure
            except Exception as error:
                atomic_json(preflight_path, dict(status='failed', job=os.environ['SLURM_JOB_ID'], error=repr(error)))
                raise
            atomic_json(preflight_path, report)
        report = json.loads(preflight_path.read_text())
        c = report['config']
        effective = output/'config.json'
        atomic_json(effective, c)
        if preflight_only:
            return
        end = stop or c['epochs']
        if end > c['epochs'] or end % 200:
            raise ValueError('Require a scheduled milestone no later than the planned horizon')
        for epoch in range(200, end+1, 200):
            target = output/f'epoch{epoch}'
            target.mkdir(exist_ok=True)
            checkpoint = target/'encoder.ckpt'
            if not checkpoint.exists():
                if completed < epoch:
                    atomic_json(output/'progress.json', dict(phase='training', target=epoch, job=os.environ['SLURM_JOB_ID']))
                    resume = ['--resume', last] if last.exists() else []
                    execute('experiments.lejepa.main', '--config', effective, '--data', DATA, '--output', output,
                            '--stop-after-epochs', epoch, *resume)
                    state = torch.load(last, map_location='cpu', weights_only=False)
                    completed = completed_epochs(state, c, report['updates_per_epoch'])
                if completed != epoch:
                    raise ValueError(f'Expected epoch {epoch}, but the rolling checkpoint is at {completed}')
                compact = dict(epoch=epoch-1, hyper_parameters=state['hyper_parameters'],
                               resume_checkpoint_sha256=digest(last))
                compact['state_dict'] = {key: value for key, value in state['state_dict'].items()
                                         if key.startswith('method.backbone.')}
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(compact, temporary)
                temporary.replace(checkpoint)
                del compact
            metrics = output/'metrics/metrics.csv'
            if metrics.exists() and not (target/'training_metrics.csv').exists():
                shutil.copyfile(metrics, target/'training_metrics.csv')
            if not (target/'challenge.json').exists():
                atomic_json(output/'progress.json', dict(phase='challenge', target=epoch, job=os.environ['SLURM_JOB_ID']))
                execute(__spec__.name, name, '--milestone', epoch)
        atomic_json(output/'progress.json', dict(phase='complete' if end == c['epochs'] else 'segment_complete',
                                                  epoch=end, job=os.environ['SLURM_JOB_ID']))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('name')
    parser.add_argument('--stop', type=int)
    parser.add_argument('--milestone', type=int)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run in a Slurm allocation')
    if args.milestone:
        output = ROOT/args.name/f'epoch{args.milestone}'
        milestone(output/'encoder.ckpt', output/'challenge.json')
    else:
        run(args.name, args.stop, args.preflight_only)


if __name__ == '__main__':
    main()
