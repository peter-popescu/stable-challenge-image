"""Replay fixed challenge batches through checkpoint encoders and trained projectors."""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from .loss import excitation, sigreg_capacities

ROOT = Path('/nbu/people/ppopescu/stable-challenge-image-next-round')
LOCAL = Path('experiment_outputs')
DATA = Path('data/train.parquet')
SEED = 94621
COMMON_BATCH = 256


def inventory():
    from ..cnn_round.handoff import HANDOFF, manifest
    from ..downstream.common import models

    history = {m['name']: m for m in models(include_new=True)}
    for name in ['tuned-200-seed42', 'jitter-200-seed42', 'statpool-200-seed42',
                 'resnet18-tuned-200-seed42']:
        spec = history[name]
        end = Path(spec['checkpoint'])
        if name == 'tuned-200-seed42':
            plan = LOCAL/'augmentation-study/seed42-200-diversity-retry/plan.json'
            checkpoints = json.loads(plan.read_text())['control_checkpoints']
            for key, filename in checkpoints.items():
                path = Path(filename)
                if not path.is_file():
                    path = path.with_suffix('.weights.ckpt')
                if int(key) < 200:
                    yield dict(spec, checkpoint=str(path), epoch=int(key))
        else:
            for path in sorted(end.parent.glob('retained-*.weights.ckpt')):
                epoch = int(re.search(r'retained-epoch-(\d+)', path.name)[1]) + 1
                if epoch < 200:
                    yield dict(spec, checkpoint=str(path), epoch=epoch)
        yield dict(spec, epoch=200, endpoint=True)

    for name in ('resnet9-no-photometric-200', 'resnet9-full-resolution-200',
                 'resnet9-reconstruction-200', 'resnet18-tuned-1600',
                 'resnet18-tuned-400'):
        base = 'resnet18' if name.startswith('resnet18') else 'resnet9'
        folder = (LOCAL/'next-round/training' if name == 'resnet18-tuned-400' else ROOT/'cnn-round')/name
        for archive in sorted(folder.glob('epoch*/encoder.ckpt'), key=lambda p: int(p.parent.name[5:])):
            epoch = int(archive.parent.name[5:])
            if base == 'resnet9' and epoch == 200:
                continue
            yield dict(name=name, backbone=base, checkpoint=str(archive), epoch=epoch,
                       endpoint=name == 'resnet18-tuned-400' and epoch == 400)
        if name == 'resnet18-tuned-400':
            for path in sorted((folder/'checkpoints').glob('retained-*.ckpt')):
                epoch = int(re.search(r'retained-epoch-(\d+)', path.name)[1]) + 1
                yield dict(name=name, backbone=base, checkpoint=str(path), epoch=epoch,
                           endpoint=epoch == 400)
        last = folder/'checkpoints/last.ckpt'
        if base == 'resnet9':
            yield dict(name=name, backbone=base, checkpoint=str(last), epoch=200, endpoint=True)
        elif name == 'resnet18-tuned-1600' and last.is_file():
            yield dict(name=name, backbone=base, checkpoint=str(last), rolling=True)

    for name in ('vit-tiny-p8-sigreg-200', 'vit-tiny-p8-localereg-200',
                 'resnet9-sigreg-matched-200', 'resnet9-localereg-200'):
        folder = ROOT/'vit-locale'/name
        backbone = 'vit-tiny-p8' if name.startswith('vit') else 'resnet9'
        for epoch in (25, 50, 100, 150, 200):
            path = folder/('checkpoints/last.ckpt' if epoch == 200 else f'epoch{epoch}/encoder.ckpt')
            yield dict(name=name, backbone=backbone, checkpoint=str(path), epoch=epoch, endpoint=epoch == 200)

    for entry in manifest()['runs']:
        name = entry['run']
        yield dict(name=name, backbone='vit-tiny-p8', checkpoint=str(HANDOFF/name/'encoder.pt'),
                   epoch=json.loads((HANDOFF/name/'args.json').read_text())['epochs'],
                   format='patrick', seed=entry['seed'], endpoint=True)
    for name in ('random-resnet9', 'random-resnet18', 'random-vit-tiny-p8'):
        yield dict(name=name, backbone=name.removeprefix('random-'), epoch=0, endpoint=True, seed=42)


def load_case(spec):
    from ..cnn_round.handoff import load_encoder as load_patrick
    from ..downstream.common import load
    from ..model import make_encoder, make_method
    from ..sweep import digest

    checkpoint = spec.get('checkpoint')
    if not checkpoint:
        return load(spec), None, None, None, None
    path = Path(checkpoint).resolve(strict=True)
    if spec.get('format') == 'patrick':
        model = load_patrick(spec)
        args = json.loads((path.parent/'args.json').read_text())
        legacy_mae = spec['name'].startswith('mae-dec4-e1600')
        if legacy_mae:
            args = dict(args, views=1, jitter=0., gray=0.)
        config = dict(args, global_views=args['views'], local_views=0, global_size=96,
                      global_scale=[args['crop_min'], 1.], crop_ratio=[.75, 4/3],
                      jitter_strength=[.4, .4, .2, .1])
        return model, None, None, config, digest(path)
    # Open once so the rolling writer can publish and prune while this reads.
    with path.open('rb') as f:
        state = torch.load(f, map_location='cpu', weights_only=False)
        import hashlib
        f.seek(0)
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    config = state['hyper_parameters']['config']
    if spec.get('rolling'):
        spec.update(epoch=int(state['global_step']) // (7432 // config['batch_size']),
                    step=int(state['global_step']), checkpoint=str(path))
    weights = state['state_dict']
    if any(key.startswith('method.projector.') for key in weights):
        method = make_method(config)
        method.load_state_dict({k.removeprefix('method.'): v for k, v in weights.items()
                                if k.startswith('method.')}, strict=True)
        return method.backbone, method.projector, method.sigreg, config, sha
    encoder = make_encoder(config)
    encoder.load_state_dict({k.removeprefix('method.backbone.'): v for k, v in weights.items()
                             if k.startswith('method.backbone.')}, strict=True)
    return encoder, None, None, config, sha


def fixed_inputs(config, spec, protocol, images, batch_id):
    from ..downstream.common import normalize
    from ..vit_transfer.train import Views as PatrickViews

    if protocol == 'common':
        from PIL import Image
        array = np.stack([np.asarray(im.resize((96, 96), Image.Resampling.BILINEAR),
                                     dtype=np.float32) / 255 for im in images])
        return [normalize(torch.from_numpy(array).permute(0, 3, 1, 2))], 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED + 10000 + batch_id)
        images = images[:config['batch_size']]
        if spec.get('format') == 'patrick':
            images = [torch.from_numpy(np.array(im)).permute(2, 0, 1) for im in images]
            views = PatrickViews(images, config)
            samples = [views[i] for i in range(len(images))]
        else:
            # Use the recipe's augmentation transforms on the already fixed images.
            from ..data import augmentation
            transforms = ([augmentation(config)] * config['global_views'] +
                          [augmentation(config, local=True)] * config['local_views'])
            samples = [tuple(transform(image) for transform in transforms) for image in images]
        return [torch.stack(group) for group in zip(*samples)], config['global_views']


def rank(weights):
    total = weights.sum()
    p = weights / total.clamp_min(torch.finfo(weights.dtype).tiny)
    return float(torch.exp(-torch.special.xlogy(p, p).sum())) if total > 0 else 0.


def geometry(values):
    values = values.double()
    n, width = values.shape
    batch_mean = values.mean(0)
    centered = values - batch_mean
    s = torch.linalg.svdvals(centered)
    eigen = s.square() / n
    raw = torch.linalg.svdvals(values)
    erank = rank(eigen)
    centered_energy = centered.square().sum(1).mean().item()
    squared_mean_norm = batch_mean.square().sum().item()
    total_energy = values.square().sum(1).mean().item()
    return dict(width=width, samples=n, rank_ceiling=min(n-1, width), effective_rank=erank,
                normalized_rank=erank / min(n-1, width), width_normalized_rank=erank / width,
                centered_singular_effective_rank=rank(s), rankme=rank(raw),
                rankme_normalized=rank(raw)/min(n, width),
                centered_energy=centered_energy, squared_mean_norm=squared_mean_norm,
                total_energy=total_energy,
                centered_fraction=centered_energy / total_energy if total_energy else 0.,
                centered_to_mean_energy_ratio=centered_energy / squared_mean_norm if squared_mean_norm else None,
                singular_values=s.tolist(), uncentered_singular_values=raw.tolist(),
                eigenvalues=eigen.tolist(), variance=centered.square().mean(0).tolist(),
                sample_norms=values.norm(dim=1).tolist())


def forward(module, x, train=False):
    if not train:
        return module(x)
    # Functional replay substitutes cloned running buffers and preserves the checkpoint's statistics.
    buffers = {name: value.clone() for name, value in module.named_buffers()}
    module.train()
    try:
        return torch.func.functional_call(module, buffers, (x,))
    finally:
        module.eval()


def readout(encoder, x, patrick):
    return encoder.pooled(x, ('gap',))['gap'] if patrick else encoder(x)


def encode(encoder, views, globals_count, *, train, patrick):
    b = len(views[0])
    groups = [views[:globals_count], views[globals_count:]]
    features = []
    for group in filter(None, groups):
        x = torch.cat(group)
        if train:
            features.append(forward(encoder, x, train=True))
        else:
            features.append(torch.cat([readout(encoder, part, patrick) for part in x.split(32)]))
    return torch.cat(features).reshape(len(views), b, -1).float()


def projected(projector, sigreg, h, *, train, batch_id):
    z = forward(projector, h.flatten(0, 1), train=train).reshape(*h.shape[:2], -1).float()
    # A fixed independent slice seed per batch, without modifying the checkpoint counter.
    step = torch.full_like(sigreg.global_step, SEED + batch_id)
    gaussian = torch.func.functional_call(sigreg, {'global_step': step}, (z.flatten(0, 1),))
    scores = sigreg_capacities(h, z, gaussian, sigreg)
    values = {key: float(value) for key, value in scores._asdict().items()}
    return dict(projector=geometry(z.mean(0)), sigreg=float(gaussian), **values,
                gap=float(scores.demand - scores.supply),
                active=float(scores.demand > scores.supply),
                transmission_limited=float(scores.transmission < scores.excitation))


@torch.inference_mode()
def run_case(spec, inputs, device):
    encoder, projector, sigreg, config, sha = load_case(spec)
    encoder = encoder.to(device).eval()
    if projector is not None:
        projector, sigreg = projector.to(device).eval(), sigreg.to(device).eval()
    records = []
    for protocol in ('common', 'native') if config else ('common',):
        for batch_id, images in enumerate(inputs):
            views, globals_count = fixed_inputs(config, spec, protocol, images, batch_id)
            views = [v.to(device) for v in views]
            h = encode(encoder, views, globals_count, train=False, patrick=spec.get('format') == 'patrick')
            summary = dict(batch=batch_id, protocol=protocol, views=len(views),
                           encoder=geometry(h.mean(0)), excitation=float(excitation(h.mean(0))))
            records.append(dict(summary, mode='encoder_eval'))
            if projector is not None:
                for train in (False, True):
                    metrics = projected(projector, sigreg, h, train=train, batch_id=batch_id)
                    records.append(dict(summary, **{k: v for k, v in metrics.items() if k != 'excitation'},
                                        mode='projector_train_bn' if train else 'projector_eval'))
                if protocol == 'native' and (spec.get('endpoint') or spec.get('rolling')):
                    train_h = encode(encoder, views, globals_count, train=True, patrick=False)
                    metrics = projected(projector, sigreg, train_h, train=True, batch_id=batch_id)
                    records.append(dict(metrics, batch=batch_id, protocol=protocol, views=len(views),
                                        encoder=geometry(train_h.mean(0)), mode='train_replay'))
    return dict(spec=spec, config=config, checkpoint_sha256=sha, records=records)


def main():
    from training_data import load_training_data
    from ..sweep import atomic_json, digest
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--device', default='cpu')
    p.add_argument('--batches', type=int, default=3)
    p.add_argument('--match', default='.')
    p.add_argument('--resume-missing', action='store_true', help='Keep successful existing checkpoint replays')
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Run on a Slurm allocation')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a.output.mkdir(parents=True, exist_ok=True)
    ds = load_training_data(str(a.data)).select_columns(['image'])
    row_ids = np.random.default_rng(SEED).choice(len(ds), (a.batches, COMMON_BATCH), replace=False)
    images = [[ds[int(i)]['image'].convert('RGB') for i in batch] for batch in row_ids]
    protocol_path = a.output/'protocol.json'
    protocol = dict(seed=SEED, batches=row_ids.tolist(), data_sha256=digest(a.data),
                    device=a.device, torch_version=torch.__version__, slurm_job=os.environ['SLURM_JOB_ID'])
    if a.resume_missing and protocol_path.is_file():
        saved = json.loads(protocol_path.read_text())
        for key in ('seed', 'batches', 'data_sha256', 'device', 'torch_version'):
            if saved[key] != protocol[key]:
                raise ValueError(f'Cannot mix replay protocols with different {key}')
    else:
        atomic_json(protocol_path, protocol)
    for spec in sorted(inventory(), key=lambda row: not (row.get("endpoint") or row.get("rolling"))):
        if not re.search(a.match, spec['name']):
            continue
        path = a.output / (f"{spec['name']}-rolling.json" if spec.get('rolling')
                           else f"{spec['name']}-{spec['epoch']:04d}.json")
        if a.resume_missing and path.is_file() and 'records' in json.loads(path.read_text()):
            continue
        spec['slurm_job'] = os.environ['SLURM_JOB_ID']
        print(f"Replay {spec}", flush=True)
        try:
            atomic_json(path, run_case(spec, images, a.device))
        except FileNotFoundError as e:
            print(f"Unavailable checkpoint: {e}", flush=True)
            atomic_json(path, dict(spec=spec, unavailable=str(e)))


if __name__ == '__main__':
    main()
