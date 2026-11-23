"""Opt-in entry points for CNN and Patrick-recipe LeJEPA with SADL.

The existing launchers validate byte hashes at resume. Keep these adapters in
their own entry point so that adding SADL cannot invalidate an existing plan.
"""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import torch

from .. import main as cnn
from ..vit_transfer.train import losses as baseline_vit_losses
from .loss import IMAGE_WEIGHT, image_weight, sigreg_capacities


@contextmanager
def capture(module):
    calls = []

    def record(_module, args, value):
        calls.append((args, value))

    handle = module.register_forward_hook(record)
    try:
        yield calls
    finally:
        handle.remove()


class Experiment(cnn.Experiment):
    def __init__(self, config):
        self.sadl_weight = image_weight(config)
        if self.sadl_weight and config.get('objective', 'sigreg') != 'sigreg':
            raise ValueError('SADL training requires the SIGReg objective')
        super().__init__(config)

    def training_step(self, batch, batch_idx):
        if not self.sadl_weight:
            return super().training_step(batch, batch_idx)
        with capture(self.method.projector) as projection, capture(self.method) as output:
            baseline = super().training_step(batch, batch_idx)
        ((h,), z), = projection
        (_, result), = output
        images = len(batch['global'][0])
        h, z = h.reshape(-1, images, h.size(-1)), z.reshape(-1, images, z.size(-1))
        sadl = sigreg_capacities(h, z, result.sigreg_loss, self.method.sigreg)
        loss = baseline + self.sadl_weight * sadl.penalty
        if not torch.isfinite(loss):
            raise FloatingPointError('SADL or total loss became nonfinite')
        metrics = dict(sadl_penalty=sadl.penalty.detach(), sadl_demand=sadl.demand,
                       sadl_supply=sadl.supply.detach(), sadl_excitation=sadl.excitation.detach(),
                       sadl_transmission=sadl.transmission.detach(),
                       sadl_active=(sadl.demand > sadl.supply).float(), sadl_total_loss=loss)
        self.log_dict(metrics, on_step=True, on_epoch=True, batch_size=images)
        return loss


def vit_losses(model, projector, sigreg, batch, config):
    weight = image_weight(config)
    if not weight:
        return baseline_vit_losses(model, projector, sigreg, batch, config)
    with capture(projector) as projection:
        total, invariance, gaussian = baseline_vit_losses(model, projector, sigreg, batch, config)
    ((h,), z), = projection
    images = len(batch[0])
    h, z = h.reshape(-1, images, h.size(-1)), z.reshape(-1, images, z.size(-1))
    penalty = sigreg_capacities(h, z, gaussian, sigreg).penalty
    return total + weight * penalty, invariance, gaussian


def run_vit(preflight_only):
    from pathlib import Path
    import os

    from ..sweep import digest
    from ..vit_transfer import train
    from ..vit_transfer.config import recipe
    from . import loss

    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Run the Patrick recipe on a Slurm GPU')
    root = train.ROOT.parent/'sadl'
    name = 'patrick-lejepa-sadl'
    original_milestone = train.milestone

    def resolved_recipe(_):
        return dict(recipe('control'), name=name, sadl_weight=IMAGE_WEIGHT,
                    sadl_sources={p.name: digest(p) for p in (Path(__file__), Path(loss.__file__))})

    def milestone(output, epoch, model, config, history, data):
        original_milestone(output, epoch, model, config, history, data)
        path = output/f'epoch{epoch}'/'projection.pt'
        if not path.exists():
            state = torch.load(output/'last.pt', map_location='cpu', weights_only=True)
            if state['history'][-1]['epoch'] != epoch:
                raise ValueError('Projector and encoder milestones differ')
            train.save(path, dict(projector=state['projector'], sigreg=state['sigreg'], epoch=epoch))

    with patch.multiple(train, ROOT=root, recipe=resolved_recipe, milestone=milestone,
                        losses=vit_losses):
        train.run(name, preflight_only)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'cnn':
        del sys.argv[1]
        with patch.object(cnn, 'Experiment', Experiment):
            cnn.main()
    elif sys.argv[1:] in (['vit'], ['vit', '--preflight-only']):
        run_vit('--preflight-only' in sys.argv)
    else:
        raise SystemExit('Usage: python -m experiments.lejepa.sadl.train cnn [LeJEPA options] | vit [--preflight-only]')


if __name__ == '__main__':
    main()
