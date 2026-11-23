"""Train a pinned Patrick-style LeJEPA recipe with resumable milestones."""
import argparse
import fcntl
import importlib.metadata
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from export_onnx import MEAN, STD
from training_data import load_training_data
from ..next_round.storage_guard import require_free_space
from ..sweep import atomic_json, digest
from ..vit_locale.class_disjoint import DATA, FOLDS
from .config import ARMS, LONG_ARM, ROOT, milestones, recipe


class Views(Dataset):
    def __init__(self, images, config):
        self.images = images
        self.transforms = []
        for kind in ('global', 'local'):
            count = config[kind+'_views']
            if not count:
                continue
            transform = v2.Compose([
                v2.RandomResizedCrop(config[kind+'_size'], scale=config[kind+'_scale'],
                                     ratio=config['crop_ratio'], interpolation=v2.InterpolationMode.BICUBIC,
                                     antialias=True),
                v2.RandomHorizontalFlip(),
                v2.RandomApply([v2.ColorJitter(*config['jitter_strength'])], p=config['jitter']),
                v2.RandomGrayscale(p=config['gray']),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(MEAN, STD),
            ])
            self.transforms.extend([transform] * count)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return tuple(transform(self.images[index]) for transform in self.transforms)


def build(config):
    from stable_pretraining.methods.lejepa import SlicedEppsPulley
    from stable_pretraining.methods.mae import MAE
    from timm.models.vision_transformer import VisionTransformer
    from ..vit_locale.vit import TinyViT

    backbone = VisionTransformer(img_size=96, patch_size=config['patch_size'],
                                 embed_dim=config['embed_dim'], depth=config['depth'],
                                 num_heads=config['heads'], num_classes=0)
    # Patrick instantiated an unused MAE decoder before the projector. Match
    # those RNG draws without retaining, optimizing or forwarding the decoder.
    unused = MAE(backbone, decoder_embed_dim=config['dec_dim'], decoder_depth=config['dec_depth'],
                 decoder_num_heads=config['dec_heads'], mask_ratio=config['mask_ratio'],
                 norm_pix_loss=not config['no_norm_pix'])
    del unused
    if config['local_views']:
        with torch.random.fork_rng(devices=[]):
            dynamic = TinyViT()
        dynamic.load_state_dict(backbone.state_dict(), strict=True)
        for original, replacement in zip(backbone.blocks, dynamic.blocks, strict=True):
            replacement.attn.fused_attn = original.attn.fused_attn
        backbone = dynamic
    dim, hidden, out = config['embed_dim'], config['proj_hidden'], config['proj_dim']
    projector = nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                              nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
                              nn.Linear(hidden, out))
    sigreg = SlicedEppsPulley(num_slices=config['slices'])
    return backbone, projector, sigreg


def parameter_groups(module, weight_decay):
    decay, exempt = [], []
    for name, parameter in module.named_parameters():
        group = exempt if parameter.ndim <= 1 or any(
            token in name for token in ('pos_embed', 'cls_token', 'mask_token')) else decay
        group.append(parameter)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=exempt, weight_decay=0.)]


def learning_rate(step, steps, config):
    warmup = config['warmup_epochs'] * steps
    if step < warmup:
        return config['lr'] * (step+1)/warmup
    position = (step-warmup) / max(1, config['epochs']*steps-warmup)
    return config['min_lr'] + (config['lr']-config['min_lr'])*.5*(1+math.cos(math.pi*position))


def features(model, images):
    return model.forward_features(images)[:, 1:].mean(1)


def losses(model, projector, sigreg, batch, config):
    globals_count = config['global_views']
    with torch.autocast('cuda', dtype=torch.float16):
        embeddings = features(model, torch.cat(batch[:globals_count]))
        if config['local_views']:
            small = features(model, torch.cat(batch[globals_count:]))
            embeddings = torch.cat((embeddings, small))
        projected = projector(embeddings)
    z = projected.float().reshape(len(batch), len(batch[0]), -1)
    invariance = (z-z[:globals_count].mean(0)).square().mean()
    gaussian = sigreg(z.flatten(0, 1))
    assert invariance.dtype == gaussian.dtype == torch.float32
    return invariance + config['sigreg_lambda']*gaussian, invariance, gaussian


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pipeline(config, images):
    seed_all(config['seed'])
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(Views(images, config), batch_size=config['batch_size'], shuffle=True,
                        num_workers=config['workers'], drop_last=True, pin_memory=True,
                        persistent_workers=config['workers'] > 0, generator=generator)
    model, projector, sigreg = (module.cuda() for module in build(config))
    decay = config['weight_decay']
    opt = torch.optim.AdamW(parameter_groups(model, decay) + parameter_groups(projector, decay),
                            lr=config['lr'], betas=(.9, .95))
    # Consume the same CPU RNG draw as Patrick's untrained ONNX export.
    torch.randn(2, 3, 96, 96)
    return loader, generator, model, projector, sigreg, opt, torch.amp.GradScaler('cuda')


def step(model, projector, sigreg, opt, scaler, views, config, lr):
    for group in opt.param_groups:
        group['lr'] = lr
    opt.zero_grad(set_to_none=True)
    batch = [view.cuda(non_blocking=True) for view in views]
    values = losses(model, projector, sigreg, batch, config)
    if not torch.isfinite(values[0]):
        raise FloatingPointError('Nonfinite LeJEPA objective')
    scale = scaler.get_scale()
    scaler.scale(values[0]).backward()
    scaler.step(opt)
    scaler.update()
    return np.asarray([float(value.detach()) for value in values]), scaler.get_scale() < scale


def preflight(config, images, output):
    from ..vit_locale.vit import TinyViT
    from .evaluate import validate_export
    from ..cnn_round.downstream import ExportReadout

    seed_all(config['seed'])
    fixed = build(recipe('control'))
    seed_all(config['seed'])
    candidate = build(config)
    for ref, actual in zip(fixed, candidate, strict=True):
        torch.testing.assert_close(ref.state_dict(), actual.state_dict(), rtol=0, atol=0)
    x = torch.stack([Views(images, config)[i][0] for i in range(4)]).cuda()
    a, b = fixed[0].cuda().eval(), candidate[0].cuda().eval()
    with torch.inference_mode():
        reference = features(a, x)
        actual = features(b, x)
        torch.testing.assert_close(reference, actual, atol=2e-5, rtol=1e-5)
        diff = (reference-actual).abs().max().item()
        if config['local_views']:
            assert b.forward_features(torch.nn.functional.interpolate(x, size=(48, 48))).shape == (4, 37, 192)
    del a, b, fixed, candidate
    torch.cuda.empty_cache()
    loader, _, model, projector, sigreg, opt, scaler = pipeline(config, images)
    initial = next(model.blocks[0].parameters()).detach().clone()
    cursor = iter(loader)
    torch.cuda.reset_peak_memory_stats()
    records = []
    for i in range(8):
        start = time.perf_counter()
        values, skipped = step(model, projector, sigreg, opt, scaler, next(cursor), config,
                               learning_rate(i, len(loader), config))
        torch.cuda.synchronize()
        records.append(dict(loss=float(values[0]), invariance=float(values[1]), sigreg=float(values[2]),
                            amp_skipped=skipped, seconds=time.perf_counter()-start))
    if sum(not row['amp_skipped'] for row in records[-4:]) < 3:
        raise FloatingPointError('Too many AMP overflows in the last four preflight updates')
    assert not torch.equal(initial, next(model.blocks[0].parameters()))
    assert all(torch.isfinite(p).all() for module in (model, projector) for p in module.parameters())
    limit = torch.cuda.get_device_properties(0).total_memory
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if reserved > .9*limit:
        raise ValueError('Insufficient training GPU memory headroom')
    # Explicit-attention evaluation adapter is also used for validated exports.
    evaluation = TinyViT()
    evaluation.load_state_dict(model.state_dict(), strict=True)
    with torch.inference_mode():
        evaluation = evaluation.cuda().eval()
        torch.testing.assert_close(features(model.eval(), x), evaluation.pooled(x, ('gap',))['gap'],
                                   atol=3e-5, rtol=1e-5)
    validate_export(ExportReadout(evaluation, {'backbone': 'vit-tiny-p8'}, 'gap'), output/'preflight.onnx')
    return dict(status='passed', job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
                peak_allocated_bytes=peak, peak_reserved_bytes=reserved, total_gpu_bytes=limit,
                fixed_dynamic_fp32_max_abs=diff, parameters=sum(p.numel() for p in model.parameters()),
                updates_per_epoch=len(loader), projected_samples=config['batch_size']*(config['global_views']+config['local_views']),
                steps=records, median_step_seconds=float(np.median([r['seconds'] for r in records[-4:]])),
                onnx=json.loads((output/'preflight.json').read_text()))


def save(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def milestone(output, epoch, model, config, history, ds):
    from ..cross_validate import probe_embeddings
    from ..downstream.common import normalize, rgb_images
    from ..vit_locale.class_disjoint import development_index
    from ..vit_locale.method import spectrum

    folder = output/f'epoch{epoch}'
    folder.mkdir(exist_ok=True)
    checkpoint = folder/'encoder.pt'
    if not checkpoint.exists():
        save(checkpoint, dict(completed_epochs=epoch, config=config,
                              state_dict={k: v.cpu() for k, v in model.state_dict().items()}))
    if (folder/'challenge.json').exists():
        return
    ids, labels, folds = development_index()
    values = {'gap': [], 'avgmaxstd': []}
    model.eval()
    with torch.inference_mode():
        for rows in np.array_split(ids, 24):
            tokens = model.forward_features(normalize(rgb_images(ds, rows).cuda()))[:, 1:]
            avg = tokens.mean(1)
            values['gap'].append(avg.cpu().numpy())
            values['avgmaxstd'].append(torch.cat((avg, tokens.amax(1), tokens.std(1, unbiased=False)), 1).cpu().numpy())
    metrics = {}
    for key, arrays in values.items():
        z = np.concatenate(arrays)
        m, *_ = probe_embeddings(np.pad(z, ((0, 0), (0, 1024-z.shape[1]))), labels, folds)
        metrics[key] = {field: m[field] for field in ('accuracy', 'macro_accuracy', 'official_local_loo_accuracy')}
    z = torch.from_numpy(np.concatenate(values['gap']))
    atomic_json(folder/'challenge.json', dict(epoch=epoch, steps=history[-1]['step'],
        cumulative_training_seconds=sum(r['seconds'] for r in history), scores=metrics,
        diagnostics=spectrum(z), checkpoint_sha256=digest(checkpoint)))
    print(f'milestone {epoch}: {metrics}', flush=True)


def run(name, preflight_only=False):
    from stable_pretraining.registry import RegistryLogger

    config = recipe(name)
    archive_epochs = milestones(name)
    output = ROOT/name
    require_free_space(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if preflight_only else 0))
        except BlockingIOError:
            print(f'{name} already has an allocation holding the run lock', flush=True)
            return
        plan = dict(config=config, data_sha256=digest(DATA), folds_sha256=digest(FOLDS),
                    versions={name: importlib.metadata.version(name) for name in
                              ('torch', 'torchvision', 'timm', 'stable-pretraining')},
                    sources={path.name: digest(path) for path in (
                        Path(__file__), Path(__file__).with_name('config.py'),
                        Path(__file__).parents[1]/'vit_locale/vit.py')})
        if (output/'plan.json').exists() and json.loads((output/'plan.json').read_text()) != plan:
            raise ValueError('Training provenance changed')
        atomic_json(output/'plan.json', plan)
        atomic_json(output/'config.json', config)
        ds = load_training_data(str(DATA))
        images = torch.from_numpy(np.stack([np.asarray(i.convert('RGB'), dtype=np.uint8)
                                            for i in ds['image']])).permute(0, 3, 1, 2).contiguous()
        assert len(images) == 7500
        preflight_path = output/'preflight-status.json'
        check = json.loads(preflight_path.read_text()) if preflight_path.exists() else {}
        if check.get('status') != 'passed' or check['gpu'] != torch.cuda.get_device_name():
            try:
                check = preflight(config, images, output)
            except Exception as error:
                atomic_json(preflight_path, dict(status='failed', error=repr(error), job=os.environ['SLURM_JOB_ID']))
                raise
            atomic_json(preflight_path, check)
            print('preflight passed', json.dumps(check), flush=True)
        if preflight_only:
            return
        torch.set_num_threads(2)
        loader, generator, model, projector, sigreg, opt, scaler = pipeline(config, images)
        history = []
        last = output/'last.pt'
        if last.exists():
            state = torch.load(last, map_location='cpu', weights_only=True)
            if state['config'] != config:
                raise ValueError('Checkpoint recipe changed')
            for key, module in [('model', model), ('projector', projector), ('sigreg', sigreg),
                                ('opt', opt), ('scaler', scaler)]:
                module.load_state_dict(state[key])
            history = state['history']
            generator.set_state(state['loader_rng'])
            torch.set_rng_state(state['cpu_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'])
            del state
        start_epoch = len(history)
        logger = RegistryLogger(output/'metrics', f'vit-transfer/{name}', tags=['vit-transfer', 'lejepa'])
        stream_path = ROOT/'logs'/f'{name}-{os.environ["SLURM_JOB_ID"]}.log'
        link = output/'metrics'/f'{name}-{os.environ["SLURM_JOB_ID"]}.out'
        if stream_path.exists() and not link.is_symlink():
            link.symlink_to(Path('../../logs')/stream_path.name)
        logger.log_hyperparams(config)
        atomic_json(output/'history.json', history)
        if start_epoch in archive_epochs:
            milestone(output, start_epoch, model, config, history, ds)
        for epoch in range(start_epoch+1, config['epochs']+1):
            model.train()
            projector.train()
            sigreg.train()
            total = np.zeros(3)
            skipped = 0
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i, views in enumerate(loader):
                step_index = (epoch-1)*len(loader)+i
                lr = learning_rate(step_index, len(loader), config)
                loss, overflow = step(model, projector, sigreg, opt, scaler, views, config, lr)
                total += loss
                skipped += overflow
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            loss, inv, gaussian = map(float, total/len(loader))
            record = dict(epoch=epoch, step=epoch*len(loader), seconds=elapsed, lr=lr, loss=loss,
                          invariance=inv, sigreg=gaussian, amp_skipped=skipped,
                          images_per_second=len(loader)*config['batch_size']/elapsed,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            history.append(record)
            save(last, dict(config=config, history=history, model=model.state_dict(), projector=projector.state_dict(),
                            sigreg=sigreg.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            loader_rng=generator.get_state(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            atomic_json(output/'history.json', history)
            logger.log_metrics({k: v for k, v in record.items() if k != 'step'}, step=record['step'])
            logger.save()
            print(json.dumps(record), flush=True)
            if epoch in archive_epochs:
                milestone(output, epoch, model, config, history, ds)
        logger.finalize('success')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('name', choices=(*ARMS, LONG_ARM))
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        parser.error('Run on a Slurm GPU')
    torch.set_num_threads(2)
    run(args.name, args.preflight_only)


if __name__ == '__main__':
    main()
