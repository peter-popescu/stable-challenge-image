"""Regressions for the next CNN objectives and their checkpoint boundary."""
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('SLURM_JOB_ID'), reason='Compute requires Slurm')


def configuration():
    config = json.loads(Path('experiments/lejepa/augmentations/control.json').read_text())
    config['n_slices'] = 8
    return config


def test_full_resolution_objective_matches_explicit_center():
    import torch
    from experiments.lejepa.model import make_method

    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = dict(configuration(), local_views=0)
    method = make_method(config).train()
    views = [torch.randn(3, 3, 96, 96) for _ in range(2)]
    result = method(global_views=views, local_views=[])
    z = method.projector(method.backbone(torch.cat(views))).reshape(2, 3, -1)
    torch.testing.assert_close(result.inv_loss, (z[0] - z[1]).square().mean() / 4)
    method.sigreg.global_step.zero_()
    torch.testing.assert_close(result.sigreg_loss, method.sigreg(z.flatten(0, 1)))
    result.loss.backward()
    assert next(method.backbone.parameters()).grad.norm() > 0


def test_full_resolution_augmentation_policy():
    from experiments.lejepa.augmentation_policy import resolve_augmentation

    config = json.loads(Path('experiments/lejepa/cnn_round/resnet9-full-resolution-200.json').read_text())
    policy = resolve_augmentation(config)
    assert policy['local_views'] == 0
    assert policy['global_views'] == 2
    assert policy['global_scale'] == [.2, 1.]
    with pytest.raises(ValueError, match='nonnegative integer'):
        resolve_augmentation(dict(config, local_views=-1))


def test_rolling_checkpoint_and_resume(tmp_path):
    import lightning as pl
    import torch
    from lightning.pytorch.callbacks import ModelCheckpoint
    from experiments.lejepa.cnn_round.train import completed_epochs

    class TinyModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.save_hyperparameters({'config': {'epochs': 3}})
            self.weight = torch.nn.Parameter(torch.tensor(1.))
            self.lrs = []

        def training_step(self, batch, batch_idx):
            self.lrs.append(self.optimizers().param_groups[0]['lr'])
            return self.weight.square()

        def configure_optimizers(self):
            opt = torch.optim.SGD(self.parameters(), lr=.2)
            return [opt], [torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.5)]

    def fit(end, resume=None):
        callback = ModelCheckpoint(dirpath=tmp_path, every_n_epochs=1, save_top_k=1, save_last='link')
        trainer = pl.Trainer(max_epochs=end, accelerator='cpu', logger=False, callbacks=[callback],
                             enable_progress_bar=False, enable_model_summary=False)
        model = TinyModel()
        trainer.fit(model, torch.utils.data.DataLoader(torch.zeros(1)), ckpt_path=resume)
        return model.lrs

    last = tmp_path/'last.ckpt'
    assert fit(1) == [.2]
    first = torch.load(last, weights_only=False)
    assert completed_epochs(first, {'epochs': 3}, 1) == 1
    assert fit(3, last) == [.1, .05]
    assert completed_epochs(torch.load(last, weights_only=False), {'epochs': 3}, 1) == 3
    assert last.is_symlink()
    assert len(list(tmp_path.glob('epoch=*.ckpt'))) == 1
    first['epoch'] = 1  # The old on-train-end save used the completed count.
    assert completed_epochs(first, {'epochs': 3}, 1) == 1


def test_reconstruction_bn_affine_gradients_and_disabled_state():
    import torch
    from experiments.lejepa.main import Experiment

    torch.set_num_threads(1)
    cfg = configuration()
    torch.manual_seed(42)
    control = Experiment(cfg)
    torch.manual_seed(42)
    disabled = Experiment(dict(cfg, reconstruction_weight=0))
    for k, v in control.state_dict().items():
        torch.testing.assert_close(v, disabled.state_dict()[k], rtol=0, atol=0)
    assert not hasattr(disabled, 'reconstruction')
    torch.manual_seed(42)
    hybrid = Experiment(dict(cfg, reconstruction_weight=.1))
    for k, v in control.state_dict().items():
        torch.testing.assert_close(v, hybrid.state_dict()[k], rtol=0, atol=0)
    x = torch.randn(3, 3, 96, 96)
    aux, encoder = hybrid.reconstruction, hybrid.method.backbone
    assert torch.equal(aux.mask(x).sum((1, 2)), torch.full((3,), 108))
    batch = dict(global_views=[x, x.flip(-1)], local_views=[x[:, :, :48, :48], x[:, :, -48:, -48:]])
    baseline = hybrid.method(**batch)
    unmasked = {k: v.clone() for k, v in encoder.named_buffers()}
    reconstruction = aux(encoder, batch['global_views'])
    assert aux.bn_0_num_batches_tracked == 1
    for k, v in encoder.named_buffers():
        torch.testing.assert_close(v, unmasked[k], rtol=0, atol=0)
    bn_weight = encoder.get_submodule(aux.bn_names[0]).weight
    grad, = torch.autograd.grad(reconstruction, (bn_weight,), retain_graph=True)
    assert grad.norm() > 0
    (baseline.loss + .1 * reconstruction).backward()
    assert torch.isfinite(aux.head.weight.grad).all() and aux.head.weight.grad.norm() > 0
    assert torch.isfinite(bn_weight.grad).all() and bn_weight.grad.norm() > 0
    assert not any('reconstruction' in key or 'bn_0_' in key for key in encoder.state_dict())
