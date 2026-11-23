"""Derive the ViT recipes from the verified training arguments."""
import json
from pathlib import Path

from ..sweep import digest

ROOT = Path('/nbu/people/ppopescu/stable-challenge-image-next-round/vit-transfer')
HANDOFF = Path('/nbu/people/averma59/ssl-encoders-handoff')
CONTROL_ARGS = HANDOFF/'lejepa-only/args.json'
CONTROL_SHA256 = '41033490d758622e0ef60c2f1bd1d1024a97e53c76343a982b7e1e659e66d2b2'
MILESTONES = (50, 100, 200, 300, 400)
ARMS = ('vit-moderate', 'vit-multicrop', 'vit-multicrop-moderate')
READOUTS = ('gap', 'cls', 'avgmaxstd', 'cls_avgmaxstd', 'block_means', 'max2')
LONG_ARM = 'vit-multicrop-1600'
LONG_MILESTONES = tuple(range(200, 1601, 200))
LONG_ENDPOINTS = (800, 1200, 1600)
LONG_REFERENCE = HANDOFF/'lejepa-only-e1600'
LONG_ARGS_SHA256 = '3e77ee5029bbddc008ae81c8dd81ef0762145a2540bdf0523d01229ef0e3531c'


def milestones(name):
    return LONG_MILESTONES if name == LONG_ARM else MILESTONES


def recipe(name):
    if name == LONG_ARM:
        path = LONG_REFERENCE/'args.json'
        if digest(path) != LONG_ARGS_SHA256:
            raise ValueError('Patrick’s 1600-epoch arguments changed')
        reference = json.loads(path.read_text())
        return dict(recipe('vit-multicrop'), name=name,
                    epochs=reference['epochs'], warmup_epochs=reference['warmup_epochs'],
                    lr=reference['lr'], min_lr=reference['min_lr'])
    if name not in ('control', *ARMS):
        raise ValueError(f'Unknown recipe {name}')
    if digest(CONTROL_ARGS) != CONTROL_SHA256:
        raise ValueError('Patrick’s control arguments changed')
    args = json.loads(CONTROL_ARGS.read_text())
    if args['recon_weight'] != 0 or args['pool'] != 'mean' or args['feature_layers'] or args['no_amp']:
        raise ValueError('Expected Patrick’s FP16 standalone LeJEPA control with native patch mean')
    moderate = name.endswith('moderate')
    multicrop = 'multicrop' in name
    cnn = json.loads(Path('experiments/lejepa/augmentations/control.json').read_text())
    args.pop('out')
    args.update(
        name=name, batch_size=128 if multicrop else args['batch_size'],
        global_size=96, global_views=args['views'], local_views=2 if multicrop else 0,
        local_size=48, global_scale=cnn['global_scale'] if multicrop else [args['crop_min'], 1.],
        local_scale=cnn['local_scale'] if multicrop else None,
        crop_ratio=cnn['crop_ratio'] if multicrop else [.75, 4/3],
        jitter_strength=[cnn[key] for key in ('jitter', 'jitter_contrast', 'jitter_saturation', 'jitter_hue')]
                        if moderate else [.4, .4, .2, .1],
        jitter=cnn['jitter_probability'] if moderate else args['jitter'],
        gray=cnn['grayscale_probability'] if moderate else args['gray'],
        interpolation='bicubic', control_args_sha256=CONTROL_SHA256,
    )
    return args
