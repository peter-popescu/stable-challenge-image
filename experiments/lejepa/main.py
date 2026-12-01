"""Offline Lightning training. Run with python -m experiments.lejepa.main."""
import argparse
import hashlib
import importlib.metadata
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import platform
import subprocess
import math
import shutil
import lightning as pl
import torch
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from .data import Views
from .augmentation_policy import augmentation_metadata
from .model import make_method
from stable_pretraining.registry import RegistryLogger


class RetainedCheckpoint(ModelCheckpoint):
    """Keep milestone checkpoints with a state key distinct from the latest saver."""


def training_budget(config, stop_after=None):
    """Limit execution while preserving config['epochs'] as the schedule horizon."""
    budget = config['epochs'] if stop_after is None else stop_after
    if not 1 <= budget <= config['epochs']:
        raise ValueError('Execution budget must be between 1 and the configured schedule horizon')
    return budget


class EpochSeed(pl.Callback):
    """Epoch-boundary resumes reproduce shuffle and augmentation RNG streams."""
    def on_train_epoch_start(self, trainer, module):
        pl.seed_everything(module.config["seed"] + trainer.current_epoch, workers=True)


class Experiment(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters({'config': config})
        self.config = config
        self.method = make_method(config)
        if config.get('distillation_weight', 0) > 0:
            from .degradation_round.distillation import prediction_head
            with torch.random.fork_rng(devices=[]):
                self.teacher_head = prediction_head(self.method.backbone.embed_dim)
        if config.get('reconstruction_weight', 0) > 0:
            from .cnn_round.objective import MaskedReconstruction
            self.reconstruction = MaskedReconstruction(self.method.backbone)

    def training_step(self, batch, batch_idx):
        if hasattr(self, 'teacher_head'):
            from .degradation_round.distillation import matching_losses
            result, distillation = matching_losses(self.method, self.teacher_head, batch)
        else:
            result = self.method(global_views=batch['global'], local_views=batch['local'])
        if not torch.isfinite(result.loss):
            raise FloatingPointError('SSL loss became nonfinite')
        for name, value in [('loss', result.loss), ('invariance', result.inv_loss),
                            ('regularizer' if 'objective' in self.config else 'sigreg', result.sigreg_loss)]:
            self.log(name, value, on_step=True, on_epoch=True,
                     batch_size=batch['global'][0].shape[0])
        loss = result.loss
        if hasattr(self, 'teacher_head'):
            loss = loss + self.config['distillation_weight'] * distillation
            if not torch.isfinite(loss):
                raise FloatingPointError('Distillation or total loss became nonfinite')
            for name, value in [('distillation', distillation), ('total_loss', loss)]:
                self.log(name, value, on_step=True, on_epoch=True, batch_size=batch['global'][0].shape[0])
        if self.config.get('reconstruction_weight', 0) > 0:
            reconstruction = self.reconstruction(self.method.backbone, batch['global'])
            loss = loss + self.config['reconstruction_weight'] * reconstruction
            if not torch.isfinite(loss):
                raise FloatingPointError('Reconstruction or total loss became nonfinite')
            for name, value in [('reconstruction', reconstruction), ('total_loss', loss)]:
                self.log(name, value, on_step=True, on_epoch=True, batch_size=batch['global'][0].shape[0])
        if 'objective' in self.config:
            self.log_dict(self.method.diagnostics, on_step=True, on_epoch=False)
        if 'objective' in self.config or self.config.get('embedding_diagnostics'):
            if batch_idx == 0:
                from .vit_locale.method import spectrum
                values = spectrum(result.embedding)
                values.update(epoch=self.current_epoch + 1, step=self.global_step)
                with (Path(self.trainer.default_root_dir) / 'embedding_spectra.jsonl').open('a') as f:
                    f.write(json.dumps(values) + '\n')
        return loss

    def on_before_optimizer_step(self, optimizer):
        if 'objective' in self.config:
            norms = torch.stack([p.grad.detach().norm() for p in self.parameters() if p.grad is not None])
            total = norms.norm()
            if not torch.isfinite(total):
                raise FloatingPointError('SSL gradient became nonfinite')
            self.log('gradient_norm_before_clip', total, on_step=True, on_epoch=False)

    def configure_optimizers(self):
        c = self.config
        opt = torch.optim.AdamW(self.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
        def scale(epoch):
            if epoch < c['warmup_epochs']:
                return (epoch + 1) / max(1, c['warmup_epochs'])
            progress = (epoch - c['warmup_epochs']) / max(1, c['epochs'] - c['warmup_epochs'])
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))
        return [opt], [torch.optim.lr_scheduler.LambdaLR(opt, scale)]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after-epochs', type=int, help='Execution limit; does not change the configured LR schedule')
    p.add_argument('--retain-every', type=int, default=0, help='Retain additional milestone checkpoints every N epochs')
    p.add_argument('--checkpoint-every', type=int, default=1, help='Update the recovery checkpoint every N epochs')
    p.add_argument('--probe-every', type=int, default=0, help='Run a clean ridge probe every N epochs')
    p.add_argument('--initialize', type=Path, help='Load SSL model weights with fresh optimizer and schedule')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--accelerator', choices=['cpu', 'gpu'], default='gpu')
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Training (including smoke) must run inside a Slurm allocation on this cluster')
    c = json.loads(a.config.read_text())
    if a.smoke:
        c.update(epochs=1, batch_size=2, workers=0, n_slices=8, warmup_epochs=0)
    if c['global_views'] < 1 or c['local_views'] < 0 or c['batch_size'] < 2:
        p.error('Require at least one global view, nonnegative local views and batch_size >= 2')
    if c['local_views'] == 0 and ('objective' in c or c['global_views'] < 2):
        p.error('The global-only LeJEPA path requires at least two global views')
    try:
        budget = training_budget(c, a.stop_after_epochs)
    except ValueError as error:
        p.error(str(error))
    if a.retain_every < 0 or a.probe_every < 0 or a.checkpoint_every < 1:
        p.error('Invalid checkpoint or probe cadence')
    if a.initialize and a.resume:
        p.error('Choose initialization or resume')
    if a.resume:
        saved = torch.load(a.resume, map_location='cpu', weights_only=False)['hyper_parameters']['config']
        if saved != c:
            p.error('Resume requires the original resolved configuration')
    pl.seed_everything(c['seed'], workers=True)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        source = a.output / 'source'
        source.mkdir(exist_ok=True)
        shutil.copytree(Path(__file__).parent, source / 'lejepa', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__'))
        for filename in ['pyproject.toml', 'uv.lock', 'training_data.py', 'export_onnx.py']:
            shutil.copy2(filename, source / filename)
    if c.get('distillation_weight', 0) > 0:
        from .degradation_round.distillation import TeacherViews
        dataset = TeacherViews(str(a.data), c, Path(c['teacher_cache']))
    else:
        dataset = Views(str(a.data), c)
    if len(dataset) < c['batch_size']:
        p.error('Dataset smaller than batch size; drop_last would yield no batches')
    digest = hashlib.sha256()
    with a.data.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    initialization = {}
    if a.initialize:
        from .sweep import digest as file_digest
        initialization = {'initialize': {'path': str(a.initialize.resolve()),
                                        'sha256': file_digest(a.initialize)}}
    metadata = {'config': c, 'augmentation': augmentation_metadata(c),
                'data': str(a.data.resolve()), 'data_sha256': digest.hexdigest(), 'dataset_size': len(dataset),
                'python': platform.python_version(), 'torch': torch.__version__,
                'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
                'git': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'git_diff': subprocess.check_output(['git', 'diff'], text=True),
                'resume': str(a.resume),
                **initialization,
                'runtime': {'stop_after_epochs': a.stop_after_epochs, 'max_epochs': budget,
                            'retain_every': a.retain_every, 'checkpoint_every': a.checkpoint_every,
                            'probe_every': a.probe_every}}
    (a.output / ('resume.json' if a.resume else 'resolved.json')).write_text(json.dumps(metadata, indent=2))
    loader = DataLoader(dataset, batch_size=c['batch_size'], shuffle=True,
                        num_workers=c['workers'], drop_last=True)
    callbacks = [EpochSeed(), LearningRateMonitor(logging_interval='step'),
                 ModelCheckpoint(dirpath=a.output / 'checkpoints',
                                 save_last='link' if c.get('rolling_checkpoint_only') else True,
                                 every_n_epochs=a.checkpoint_every, save_top_k=1, monitor=None)]
    if a.probe_every:
        from .degradation_round.milestone_probe import CleanProbe
        callbacks.append(CleanProbe(a.probe_every, a.output))
    if c.get('resource_metrics', False):
        from .resources import ResourceMetrics
        callbacks.insert(1, ResourceMetrics(a.output))
    if a.retain_every:
        callbacks.append(RetainedCheckpoint(
            dirpath=a.output / 'checkpoints', filename='retained-epoch-{epoch:03d}-step-{step}',
            auto_insert_metric_name=False, every_n_epochs=a.retain_every,
            save_top_k=-1, save_last=False, monitor=None))
    trainer = pl.Trainer(accelerator=a.accelerator, devices=1, max_epochs=budget,
                         default_root_dir=a.output, gradient_clip_val=c.get('gradient_clip'),
                         deterministic=True, precision='32-true',
                         limit_train_batches=2 if a.smoke else 1.0,
                         logger=RegistryLogger(
                             run_dir=a.output / 'metrics',
                             run_id=str(a.output.resolve().relative_to(Path.cwd().resolve()))
                             if a.output.resolve().is_relative_to(Path.cwd().resolve())
                             else str(a.output.resolve()),
                             tags=['lejepa', c.get('backbone', 'resnet9'), 'smoke' if a.smoke else 'training'],
                             flush_logs_every_n_steps=10), log_every_n_steps=1,
                         callbacks=callbacks)
    experiment = Experiment(c)
    if a.initialize:
        saved = torch.load(a.initialize, map_location='cpu', weights_only=False)
        experiment.method.load_state_dict(
            {name.removeprefix('method.'): value for name, value in saved['state_dict'].items()
             if name.startswith('method.')}, strict=True)
    trainer.fit(experiment, loader, ckpt_path=str(a.resume) if a.resume else None)


if __name__ == '__main__':
    main()
