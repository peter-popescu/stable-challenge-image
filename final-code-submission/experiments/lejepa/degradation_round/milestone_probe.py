"""Clean ridge monitoring at recovery milestones."""
import lightning as pl
import numpy as np
import torch

from evaluate import Ridge
from training_data import load_training_data
from ..reproduction import normalize, rgb_images, atomic_json, development_index


class CleanProbe(pl.Callback):
    def __init__(self, every, output, data):
        self.every = every
        self.output = output
        self.images = None
        self.data = data

    @torch.inference_mode()
    def on_train_epoch_end(self, trainer, module):
        epoch = trainer.current_epoch + 1
        if epoch % self.every:
            return
        if self.images is None:
            ids, self.labels, _ = development_index(self.data)
            ds = load_training_data(str(self.data)).select_columns(['image'])
            self.images = normalize(rgb_images(ds, ids))
        encoder = module.method.backbone
        was_training = encoder.training
        encoder.eval()
        try:
            features = torch.cat([encoder(x.to(module.device)).cpu()
                                  for x in self.images.split(32)]).numpy()
        finally:
            encoder.train(was_training)
        ridge = Ridge().fit(features, self.labels)
        atomic_json(self.output / f'clean-probe-epoch-{epoch:03d}.json',
                    dict(epoch=epoch, step=trainer.global_step,
                         loo=float(np.mean(ridge.loo_pred == self.labels)),
                         ridge_lambda=float(ridge.lam)))
