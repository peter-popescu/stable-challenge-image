"""Cache Patrick's clean ViT targets and calibrate matched R18 continuations."""
import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
from statistics import median

import lightning as pl
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from training_data import load_training_data
from ..data import Views
from ..model import make_method
from ..reproduction import atomic_json, digest, rgb_images, normalize
from ..vit_locale.vit import TinyViT

TEACHER = 'hyb-w03-e1600'
TEACHER_DIM = 192
TRAIN_IMAGES = 7500


class TeacherViews(Views):
    def __init__(self, path, config, cache):
        super().__init__(path, config)
        record = json.loads(cache.with_suffix('.json').read_text())
        if record['data_sha256'] != digest(path) or record['targets_sha256'] != digest(cache):
            raise ValueError('Mismatch between teacher cache, its manifest and training data')
        targets = torch.from_numpy(np.load(cache))
        if targets.shape != (len(self), TEACHER_DIM) or targets.dtype != torch.float32:
            raise ValueError('Teacher targets must match dataset row order and teacher width')
        torch.testing.assert_close(targets.norm(dim=1), torch.ones(len(self)), atol=1e-5, rtol=1e-5)
        self.targets = targets

    def __getitem__(self, index):
        return dict(super().__getitem__(index), teacher=self.targets[index])


def prediction_head(width):
    return nn.Linear(width, TEACHER_DIM)


def matching_losses(method, head, batch):
    # Upstream's diagnostic embedding is detached. Capture the first backbone
    # output, which is the already computed view-major batch of global features.
    globals_only = []

    def capture(module, args, features):
        if not globals_only:
            globals_only.append(features)

    with method.backbone.register_forward_hook(capture):
        result = method(global_views=batch['global'], local_views=batch['local'])
    target = batch['teacher']
    predicted = head(globals_only[0]).reshape(len(batch['global']), len(target), TEACHER_DIM)
    matching = 1 - F.cosine_similarity(predicted, target.unsqueeze(0), dim=-1).mean()
    return result, matching


def load_teacher(checkpoint):
    artifact = torch.load(checkpoint, map_location='cpu', weights_only=True)
    expected = dict(img_size=96, patch_size=8, embed_dim=192, depth=10, num_heads=3, num_classes=0)
    if artifact['config'] != expected:
        raise ValueError('Teacher checkpoint does not use the archived ViT architecture')
    teacher = TinyViT()
    teacher.load_state_dict(artifact['state_dict'], strict=True)
    return teacher.eval().requires_grad_(False)


def cache_teacher(output, checkpoint, data, device):
    plan = dict(teacher_sha256=digest(checkpoint), data_sha256=digest(data),
                readout='normalized final patch mean', rows=TRAIN_IMAGES, order='source row order')
    cache = output / 'teacher-targets.npy'
    marker = cache.with_suffix('.json')
    if marker.exists():
        saved = json.loads(marker.read_text())
        if any(saved.get(key) != value for key, value in plan.items()) or saved['targets_sha256'] != digest(cache):
            raise ValueError('Existing teacher cache provenance changed')
        return cache
    images = load_training_data(str(data)).select_columns(['image'])
    if len(images) != TRAIN_IMAGES:
        raise ValueError('Expected the original challenge training images')
    teacher = load_teacher(checkpoint).to(device)
    with torch.inference_mode():
        chunks = []
        for offset in range(0, len(images), 32):
            inputs = rgb_images(images, range(offset, min(offset + 32, len(images))))
            inputs = normalize(inputs.to(device))
            chunks.append(F.normalize(teacher.pooled(inputs, ('gap',))['gap'], dim=1).cpu())
        targets = torch.cat(chunks)
    torch.testing.assert_close(targets.norm(dim=1), torch.ones(TRAIN_IMAGES), atol=1e-5, rtol=1e-5)
    tmp = cache.with_suffix('.tmp.npy')
    np.save(tmp, targets.numpy())
    tmp.replace(cache)
    atomic_json(marker, dict(plan, targets_sha256=digest(cache)))
    return cache


def gradient_norm(loss, params):
    gradients = torch.autograd.grad(loss, params, retain_graph=True)
    return torch.stack([grad.detach().norm() for grad in gradients]).norm().item()


def calibrate(config, checkpoint, cache, data):
    pl.seed_everything(config['seed'], workers=True)
    torch.use_deterministic_algorithms(True)
    method = make_method(config).cuda().train()
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = {key.removeprefix('method.'): value for key, value in saved['state_dict'].items()
             if key.startswith('method.')}
    method.load_state_dict(state, strict=True)
    del saved, state
    head = prediction_head(method.backbone.embed_dim).cuda()
    dataset = TeacherViews(str(data), config, cache)
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, generator=generator,
                        num_workers=config['workers'], drop_last=True)
    # Measure the shared last stage on real augmented batches for both losses.
    params = tuple(method.backbone.stages[-1].parameters())
    rows = []
    for step, batch in enumerate(loader):
        views = {key: [x.cuda() for x in batch[key]] for key in ('global', 'local')}
        views['teacher'] = batch['teacher'].cuda()
        result, matching = matching_losses(method, head, views)
        ssl_norm = gradient_norm(result.loss, params)
        matching_norm = gradient_norm(matching, params)
        row = dict(ssl=float(result.loss.detach()), matching=float(matching.detach()),
                   ssl_grad_norm=ssl_norm, matching_grad_norm=matching_norm)
        if min(ssl_norm, matching_norm) <= 0 or not all(np.isfinite(v) for v in row.values()):
            raise FloatingPointError(f'Invalid distillation calibration: {row}')
        rows.append(row)
        del result, matching
        if step == 7:
            break
    return rows


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--teacher', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--calibrate-from', type=Path, help='Optional historical gradient calibration (CUDA)')
    parser.add_argument('--student-config', type=Path)
    args = parser.parse_args()
    if args.calibrate_from and (args.device != 'cuda' or args.student_config is None):
        parser.error('Calibration requires CUDA and --student-config')
    if not args.data.is_file():
        parser.error(f'Training parquet does not exist: {args.data}')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    args.output.mkdir(parents=True, exist_ok=True)
    cache = cache_teacher(args.output, args.teacher, args.data, args.device)
    print(cache)
    if args.calibrate_from:
        config = json.loads(args.student_config.read_text())
        config.update(epochs=100, lr=3e-4, warmup_epochs=5, rolling_checkpoint_only=True)
        rows = calibrate(config, args.calibrate_from, cache, args.data)
        ratio = median(row['ssl_grad_norm'] / row['matching_grad_norm'] for row in rows)
        atomic_json(args.output / 'calibration.json',
                    dict(student_sha256=digest(args.calibrate_from), gradients='last residual stage',
                         batches=rows, weights={'control': 0., 'low': .25 * ratio, 'high': .75 * ratio}))


if __name__ == '__main__':
    main()
