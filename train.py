"""DINO + KoLeo on a compact wide ResNet-18. See README.md for reproduction."""

import argparse
import copy
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import tempfile

from datasets import Dataset as ParquetDataset
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
import numpy as np
import onnx
import onnxruntime as ort
import stable_pretraining as spt
from stable_pretraining.callbacks import TeacherStudentCallback
from stable_pretraining.methods.dino import DINO
from stable_pretraining.optim.lr_scheduler import LinearWarmupCosineAnnealing
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models.resnet import BasicBlock

from evaluate import MEAN, STD, evaluate, support_query

PRESETS = {"online": 0.3, "degraded": 0.3, "baseline": 0.0}


@dataclass(frozen=True)
class Config:
    """Default: the recipe behind the user's 69.53% online submission."""

    width: int = 40
    epochs: int = 500
    schedule_epochs: int = 500
    batch_size: int = 64
    seed: int = 42
    lr: float = 0.0015
    weight_decay: float = 0.01
    teacher_momentum: float = 0.996
    koleo_weight: float = 0.05
    local_crops: int = 2
    projector_hidden_dim: int = 1024
    projector_bottleneck_dim: int = 128
    n_prototypes: int = 4096
    teacher_temperature: float = 0.07
    center_momentum: float = 0.9
    global_crop_min: float = 0.4
    local_crop_min: float = 0.05
    local_crop_max: float = 0.4
    color_jitter_strength: float = 1.0
    solarize_probability: float = 0.2
    blur_sigma_max: float = 2.0
    degradation_probability: float = 0.3
    noise_std: float = 0.02
    extra_blur_sigma: float = 0.5

    def validate(self):
        if self.width not in (32, 40):
            raise ValueError(
                "width must be 32 or 40 to retain the compact model budget"
            )
        for key in (
            "epochs",
            "schedule_epochs",
            "batch_size",
            "projector_hidden_dim",
            "projector_bottleneck_dim",
            "n_prototypes",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.schedule_epochs < self.epochs:
            raise ValueError("schedule_epochs must be at least epochs")
        if self.batch_size < 2 or self.n_prototypes < 2:
            raise ValueError("batch_size and n_prototypes must be at least 2")
        if self.local_crops < 0 or self.seed < 0:
            raise ValueError("local_crops and seed must be nonnegative")
        for key in (
            "lr",
            "weight_decay",
            "koleo_weight",
            "noise_std",
            "extra_blur_sigma",
            "color_jitter_strength",
        ):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.lr <= 0 or not 0 < self.teacher_momentum < 1:
            raise ValueError("Use positive lr and teacher_momentum in (0, 1)")
        if not 0 <= self.center_momentum < 1:
            raise ValueError("center_momentum must be in [0, 1)")
        if not math.isfinite(self.teacher_temperature) or self.teacher_temperature <= 0:
            raise ValueError("Invalid teacher temperature")
        if (
            not 0 < self.global_crop_min <= 1
            or not 0 < self.local_crop_min <= self.local_crop_max <= 1
        ):
            raise ValueError("Invalid crop fractions")
        if not 0.1 < self.blur_sigma_max < float("inf"):
            raise ValueError("blur_sigma_max must exceed 0.1")
        if (
            not 0 <= self.solarize_probability <= 1
            or not 0 <= self.degradation_probability <= 1
        ):
            raise ValueError("Invalid probability")
        return self


class ResNet18(nn.Module):
    """Two BasicBlocks per stage; stride-one 3x3 stem; no initial max-pool."""

    def __init__(self, width=40):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        stages, incoming = [], width
        for index, channels in enumerate((width, width * 2, width * 4, width * 8)):
            stride = 1 if index == 0 else 2
            downsample = None
            if stride != 1 or channels != incoming:
                downsample = nn.Sequential(
                    nn.Conv2d(incoming, channels, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(channels),
                )
            stages.append(
                nn.Sequential(
                    BasicBlock(
                        incoming, channels, stride=stride, downsample=downsample
                    ),
                    BasicBlock(channels, channels),
                )
            )
            incoming = channels
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward_features(self, image):
        return self.stages(self.stem(image))

    def forward(self, image):
        return self.pool(self.forward_features(image)).flatten(1)


class NormalizedPrototypes(nn.Linear):
    def forward(self, features):
        return F.linear(features, F.normalize(self.weight, dim=1))


class CNNTeacherStudentWrapper(spt.TeacherStudentWrapper):
    @torch.no_grad()
    def update_teacher(self):
        super().update_teacher()
        if self.training and self.ema_coefficient.item() != 1:
            for teacher, student in zip(self.teacher.buffers(), self.student.buffers()):
                if not teacher.is_floating_point():
                    teacher.copy_(student)


def koleo_loss(features):
    """First global view only: different rows are different source images."""
    with torch.autocast(device_type=features.device.type, enabled=False):
        features = F.normalize(features.float(), dim=-1, eps=1e-8)
        with torch.no_grad():
            similarities = features @ features.T
            similarities.fill_diagonal_(float("-inf"))
            neighbors = similarities.argmax(1)
        return (
            -(features - features[neighbors]).norm(dim=1).clamp_min(1e-8).log().mean()
        )


def degrade(images, cfg):
    """Optional student-only corruption; baseline probability 0 preserves RNG."""
    if not cfg.degradation_probability or not (cfg.noise_std or cfg.extra_blur_sigma):
        return images
    with torch.autocast(device_type=images.device.type, enabled=False):
        selected = (
            torch.rand((len(images), 1, 1, 1), device=images.device)
            < cfg.degradation_probability
        )
        if not selected.any():
            return images
        mean = images.new_tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = images.new_tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
        rgb = images.float() * std + mean
        if cfg.extra_blur_sigma:
            positions = torch.arange(-1, 2, device=images.device, dtype=torch.float32)
            kernel = torch.exp(-0.5 * (positions / cfg.extra_blur_sigma).square())
            kernel /= kernel.sum()
            kernel2d = (kernel[:, None] * kernel[None, :]).expand(3, 1, -1, -1)
            rgb = F.conv2d(F.pad(rgb, (1, 1, 1, 1), mode="reflect"), kernel2d, groups=3)
        if cfg.noise_std:
            rgb = rgb + cfg.noise_std * torch.randn_like(rgb)
        changed = ((rgb.clamp(0, 1) - mean) / std).to(images.dtype)
        return torch.where(selected, changed, images)


def learning_rate_schedule(optimizer, module):
    steps = math.ceil(
        int(module.trainer.estimated_stepping_batches)
        * module.config.schedule_epochs
        / module.trainer.max_epochs
    )
    if steps < 2:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1)
    return LinearWarmupCosineAnnealing(
        optimizer, total_steps=steps, peak_step=max(1, int(0.1 * steps))
    )


class DINOModel(DINO):
    """Use stable-pretraining's DINO objective; retain only the chosen CNN recipe."""

    def __init__(self, config=None, training_data_sha256=None):
        cfg = Config(**(config or {})).validate()
        super().__init__(
            encoder_name=ResNet18(cfg.width).eval(),
            pretrained=False,
            projector_hidden_dim=cfg.projector_hidden_dim,
            projector_bottleneck_dim=cfg.projector_bottleneck_dim,
            n_prototypes=cfg.n_prototypes,
            temperature_teacher=cfg.teacher_temperature,
            center_momentum=cfg.center_momentum,
            warmup_epochs_temperature_teacher=min(30, max(1, cfg.schedule_epochs // 3)),
        )
        self.config = cfg
        self.backbone = CNNTeacherStudentWrapper(self.backbone.student)
        self.backbone.train(self.training)
        projector = self.projector.student
        projector[-1] = NormalizedPrototypes(
            cfg.projector_bottleneck_dim, cfg.n_prototypes, bias=False
        )
        for layer in projector.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.projector = spt.TeacherStudentWrapper(projector)
        for wrapper in (self.backbone, self.projector):
            wrapper.base_ema_coefficient.fill_(cfg.teacher_momentum)
            wrapper.ema_coefficient.fill_(cfg.teacher_momentum)
        # Version 0.1.8 keeps the center as an ordinary attribute; checkpoint it.
        del self.dino_loss.center
        self.dino_loss.register_buffer("center", torch.zeros(1, cfg.n_prototypes))
        self.save_hyperparameters(
            {"config": asdict(cfg), "training_data_sha256": training_data_sha256}
        )
        self.optim = {
            "optimizer": {
                "type": "AdamW",
                "lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
                "exclude_bias_norm": True,
            },
            "scheduler": learning_rate_schedule,
            "interval": "step",
            "gradient_clip_val": 3.0,
        }

    def forward(self, batch, stage="fit"):
        captured, handles = [], []
        if self.training and self.config.degradation_probability:
            handles.append(
                self.backbone.student.register_forward_pre_hook(
                    lambda module, inputs: (
                        degrade(inputs[0], self.config),
                        *inputs[1:],
                    )
                )
            )
        if self.config.koleo_weight:

            def capture(module, inputs, features):
                if not captured:
                    captured.append(features)

            handles.append(self.backbone.student.register_forward_hook(capture))
        try:
            output = super().forward(
                global_views=batch["global_views"], local_views=batch["local_views"]
            )
        finally:
            for handle in handles:
                handle.remove()
        size = len(batch["global_views"][0])
        loss = output.loss
        if self.config.koleo_weight:
            regularizer = koleo_loss(captured[0][:size])
            loss = loss + self.config.koleo_weight * regularizer
            self.log(
                "train/koleo_loss",
                regularizer,
                on_step=False,
                on_epoch=True,
                batch_size=size,
            )
        self.dino_loss.apply_center_update()
        if not torch.isfinite(loss):
            raise FloatingPointError("DINO loss is non-finite")
        self.log(
            "train/dino_loss",
            output.loss,
            on_step=False,
            on_epoch=True,
            batch_size=size,
        )
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=size,
        )
        return {"loss": loss, "embedding": output.embedding}

    def after_manual_backward(self):
        if self.current_epoch < 1:
            for parameter in self.projector.student[-1].parameters():
                parameter.grad = None


class TeacherEMA(TeacherStudentCallback):
    def _update_all_wrappers(self, trainer, pl_module):
        horizon = pl_module.config.schedule_epochs
        if horizon == trainer.max_epochs:
            return super()._update_all_wrappers(trainer, pl_module)
        if not self._wrapper_found:
            return
        for module in pl_module.modules():
            if isinstance(module, spt.TeacherStudentWrapper):
                module.update_ema_coefficient(trainer.current_epoch, horizon)
                module.update_teacher()
                if hasattr(module, "_mark_updated"):
                    module._mark_updated()


def crop_transform(size, scale, blur_probability, cfg, solarize=False):
    operations = [
        T.RandomResizedCrop(
            size, scale=scale, interpolation=T.InterpolationMode.BICUBIC
        ),
        T.RandomHorizontalFlip(),
        T.RandomApply(
            [
                T.ColorJitter(
                    *(v * cfg.color_jitter_strength for v in (0.4, 0.4, 0.2, 0.1))
                )
            ],
            p=0.8,
        ),
        T.RandomGrayscale(p=0.2),
        T.RandomApply(
            [T.GaussianBlur(9, sigma=(0.1, cfg.blur_sigma_max))], p=blur_probability
        ),
    ]
    if solarize:
        operations.append(T.RandomSolarize(128, p=cfg.solarize_probability))
    return T.Compose([*operations, T.ToTensor(), T.Normalize(MEAN, STD)])


class TrainingViews(Dataset):
    def __init__(self, path, cfg, limit=None):
        self.images = ParquetDataset.from_parquet(str(path)).select_columns(["image"])
        if limit is not None:
            self.images = self.images.select(range(min(limit, len(self.images))))
        self.globals = [
            crop_transform(96, (cfg.global_crop_min, 1.0), 1.0, cfg),
            crop_transform(96, (cfg.global_crop_min, 1.0), 0.1, cfg, True),
        ]
        self.locals = crop_transform(
            48, (cfg.local_crop_min, cfg.local_crop_max), 0.5, cfg
        )
        self.local_crops = cfg.local_crops

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]["image"].convert("RGB")
        return {
            "global_views": [transform(image) for transform in self.globals],
            "local_views": [self.locals(image) for _ in range(self.local_crops)],
        }


class SubmissionEncoder(nn.Module):
    """Frozen EMA teacher: mean 320 + max 320, then zero-pad to 1024."""

    def __init__(self, encoder, readout="average-max"):
        super().__init__()
        self.encoder, self.readout = encoder, readout

    def forward(self, image):
        spatial = self.encoder.forward_features(image)
        result = spatial.mean((2, 3))
        if self.readout == "average-max":
            result = torch.cat((result, spatial.amax((2, 3))), 1)
        return F.pad(result, (0, 1024 - result.shape[1]))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_model(model, path, readout="average-max", threads=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = SubmissionEncoder(
        copy.deepcopy(model.backbone.teacher).cpu().eval(), readout
    ).eval()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    with torch.random.fork_rng(devices=[]):
        example = torch.randn(2, 3, 96, 96)
        torch.onnx.export(
            wrapper,
            (example,),
            str(path),
            input_names=["image"],
            output_names=["embedding"],
            dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        if path.stat().st_size > 20 * 2**20:
            raise ValueError("Export exceeds 20 MiB")
        onnx.checker.check_model(str(path))
        session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        width = model.config.width * 8 * (2 if readout == "average-max" else 1)
        for batch in (1, 2, 3):
            image = torch.randn(batch, 3, 96, 96)
            with torch.no_grad():
                expected = wrapper(image).numpy()
            actual = session.run(None, {"image": image.numpy()})[0]
            if (
                actual.shape != (batch, 1024)
                or not np.isfinite(actual).all()
                or np.count_nonzero(actual[:, width:])
            ):
                raise ValueError("Invalid ONNX output or padding")
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    return path


class Probe(pl.Callback):
    """Optional monitoring only; query labels never enter SSL or model selection."""

    def __init__(self, data, support, output, every=5, threads=2):
        self.data, self.support, self.output, self.every, self.threads = (
            data,
            support,
            Path(output),
            every,
            threads,
        )

    def on_train_epoch_end(self, trainer, model):
        epoch = trainer.current_epoch + 1
        if epoch != 1 and epoch % self.every and epoch != trainer.max_epochs:
            return
        with tempfile.TemporaryDirectory(prefix="dino-probe-") as directory:
            path = export_model(
                model, Path(directory) / "model.onnx", threads=self.threads
            )
            result = (
                support_query(path, self.support, self.data, self.threads)
                if self.support
                else evaluate(str(path), str(self.data), self.threads)
            )
        result.update(
            epoch=epoch,
            protocol="support_query" if self.support else "training_image_loo",
        )
        with (self.output / "probe-history.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        prefix = "holdout" if self.support else "probe"
        metrics = {
            f"{prefix}/accuracy": result["score"],
            "epoch": trainer.current_epoch,
        }
        if "macro_accuracy" in result:
            metrics[f"{prefix}/macro_accuracy"] = result["macro_accuracy"]
        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=trainer.global_step)
        print(
            f"Epoch {epoch}: {result['protocol']} accuracy {result['score']:.2%}",
            flush=True,
        )


def load_model(path):
    """Load this package's checkpoint, or import a supported original best-run export."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    hp = saved["hyper_parameters"]
    if "config" in hp:
        model = DINOModel(hp["config"], hp.get("training_data_sha256"))
    else:
        if (
            hp.get("backbone") not in ("resnet18_small", "resnet18_wide")
            or hp.get("sigreg_weight", 0)
            or hp.get("spatial_weight", 0)
            or hp.get("distill_teacher_config")
            or hp.get("teacher_assignment", "center") != "center"
            or hp.get("local_loss_weight", 1) != 1
            or not hp.get("normalize_prototypes", False)
            or hp.get("student_noise_std", 0)
        ):
            raise ValueError(
                "Legacy export supports the chosen normalized-prototype ResNet-18 recipes only"
            )
        values = {f.name: hp[f.name] for f in fields(Config) if f.name in hp}
        values.update(hp.get("augmentation", {}))
        values = {k: v for k, v in values.items() if k in Config.__dataclass_fields__}
        values["width"] = 40 if hp["backbone"] == "resnet18_wide" else 32
        # Legacy checkpoints without this intervention retain their original recipe.
        values["degradation_probability"] = 0.0
        if values.get("schedule_epochs") is None:
            values["schedule_epochs"] = values.get("epochs", 500)
        if values.get("local_crops") is None:
            values["local_crops"] = 2
        extra = hp.get("view_degradation")
        if extra:
            if (
                extra["placement"] != "student"
                or extra.get("start_epoch", 0)
                or extra.get("ramp_epochs", 0)
                or extra.get("kernel_size", 3) != 3
            ):
                raise ValueError(
                    "Legacy export supports constant student-only degradation"
                )
            values.update(
                degradation_probability=extra["probability"],
                noise_std=extra["noise_std"],
                extra_blur_sigma=extra["blur_sigma"],
            )
        model = DINOModel(values, hp.get("training_data_sha256"))
    model.load_state_dict(saved["state_dict"], strict=True)
    return model, saved


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data/train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("runs/dino"))
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        default=None,
        help="online/degraded: 69.53%% recipe; baseline: previous 68.17%% recipe",
    )
    for field in fields(Config):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=type(field.default),
            default=None,
            help=f"Default: {field.default}",
        )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--accelerator", choices=("auto", "cpu", "gpu", "mps"), default="auto"
    )
    parser.add_argument(
        "--precision", choices=("16-mixed", "bf16-mixed", "32-true"), default=None
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--export-checkpoint", type=Path)
    parser.add_argument(
        "--export-readout", choices=("average-max", "average"), default="average-max"
    )
    parser.add_argument("--probe-data", type=Path)
    parser.add_argument("--probe-support-data", type=Path)
    parser.add_argument("--probe-every", type=int, default=5)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="dino-experiment")
    parser.add_argument("--wandb-name")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="One CPU epoch on 4 images, two steps; retains the full head",
    )
    args = parser.parse_args(argv)
    if not args.export_checkpoint and args.export_readout != "average-max":
        parser.error("export-readout is only used with export-checkpoint")
    if args.resume and args.export_checkpoint:
        parser.error("Choose resume or export-checkpoint")
    if args.workers < 0 or args.probe_every < 1:
        parser.error("workers must be nonnegative and probe-every positive")
    if args.probe_support_data and not args.probe_data:
        parser.error("probe-support-data requires probe-data")
    return args


def main(argv=None):
    args = parse_args(argv)
    if (
        not args.resume
        and not args.export_checkpoint
        and args.output.exists()
        and any(args.output.iterdir())
    ):
        raise FileExistsError("Choose a fresh output directory, or use --resume")
    args.output.mkdir(parents=True, exist_ok=True)
    spt.set(cache_dir=str((args.output / "spt-cache").resolve()))
    if args.export_checkpoint:
        model, _ = load_model(args.export_checkpoint)
        path = export_model(model, args.output / "model.onnx", args.export_readout)
        print(json.dumps({"model": str(path), "sha256": sha256(path)}))
        return
    if not args.data.is_file():
        raise FileNotFoundError(
            f"Provide the official training parquet at {args.data}; data are not included"
        )
    model, saved = load_model(args.resume) if args.resume else (None, None)
    if saved and "config" not in saved["hyper_parameters"]:
        raise ValueError(
            "Legacy checkpoints support export only; resume them with the original code"
        )
    cfg = model.config if model else Config()
    overrides = {
        field.name: getattr(args, field.name)
        for field in fields(Config)
        if getattr(args, field.name) is not None
    }
    if args.preset:
        overrides.setdefault("degradation_probability", PRESETS[args.preset])
    if not args.resume and args.epochs is not None and args.schedule_epochs is None:
        overrides["schedule_epochs"] = args.epochs
    if args.resume:
        for key, value in overrides.items():
            if key != "epochs" and value != getattr(cfg, key):
                raise ValueError(
                    f"Resume must retain {key}; start a fresh run for an ablation"
                )
    if args.smoke_test:
        overrides.update(
            batch_size=2, epochs=args.epochs if args.epochs is not None else 1
        )
        overrides.setdefault("schedule_epochs", cfg.schedule_epochs)
        args.workers, args.accelerator, args.precision = 0, "cpu", "32-true"
        torch.set_num_threads(2)
    cfg = replace(cfg, **overrides).validate()
    pl.seed_everything(cfg.seed, workers=True)
    training_hash = sha256(args.data)
    if model:
        if model.hparams.training_data_sha256 != training_hash:
            raise ValueError("Resume requires the original training-data hash")
        model.config = cfg
        model.hparams.config = asdict(cfg)
    else:
        model = DINOModel(asdict(cfg), training_hash)
    dataset = TrainingViews(args.data, cfg, 4 if args.smoke_test else None)
    if len(dataset) < cfg.batch_size:
        raise ValueError("Not enough images for one complete batch")
    if args.probe_support_data and sha256(args.probe_support_data) != training_hash:
        raise ValueError("Probe support must be the SSL training parquet")
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    precision = args.precision or (
        "32-true"
        if args.accelerator == "cpu" or not torch.cuda.is_available()
        else "16-mixed"
    )
    loggers = [CSVLogger(str(args.output), name="logs")]
    if args.wandb:
        loggers.append(
            WandbLogger(
                project=args.wandb_project,
                name=args.wandb_name,
                save_dir=str(args.output),
                log_model=False,
            )
        )
    callbacks = [
        TeacherEMA(),
        ModelCheckpoint(
            dirpath=args.output / "checkpoints",
            save_last=True,
            save_top_k=1,
            filename="epoch-{epoch:04d}",
            auto_insert_metric_name=False,
            every_n_epochs=1,
            save_on_train_epoch_end=True,
        ),
    ]
    if args.probe_data:
        callbacks.append(
            Probe(
                args.probe_data,
                args.probe_support_data,
                args.output,
                args.probe_every,
                2,
            )
        )
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "torchvision",
            "stable-pretraining",
            "lightning",
            "onnxruntime",
        )
    }
    metadata = {
        "config": asdict(cfg),
        "preset": args.preset
        or ("online" if cfg.degradation_probability else "baseline"),
        "smoke_test": args.smoke_test,
        "training_data_sha256": training_hash,
        "precision": precision,
        "versions": versions,
        "encoder_parameters": sum(
            p.numel() for p in model.backbone.student.parameters()
        ),
        "readout": "average-max",
        "readout_dimensions": cfg.width * 16,
        "pretrained": False,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2))
    if args.wandb:
        loggers[-1].log_hyperparams(metadata)
    max_steps = (
        (int(saved.get("global_step", 0)) if saved else 0) + 2
        if args.smoke_test
        else -1
    )
    trainer = pl.Trainer(
        max_epochs=cfg.epochs,
        max_steps=max_steps,
        accelerator=args.accelerator,
        devices=1,
        precision=precision,
        deterministic="warn",
        logger=loggers,
        callbacks=callbacks,
        log_every_n_steps=1 if args.smoke_test else 10,
        enable_model_summary=False,
    )
    status = 1
    try:
        trainer.fit(
            model,
            train_dataloaders=loader,
            ckpt_path=str(args.resume) if args.resume else None,
        )
        trainer.save_checkpoint(args.output / "checkpoints/last.ckpt")
        path = export_model(model, args.output / "model.onnx")
        metadata.update(model_sha256=sha256(path), model_bytes=path.stat().st_size)
        (args.output / "config.json").write_text(json.dumps(metadata, indent=2))
        status = 0
    finally:
        if args.wandb:
            import wandb

            if wandb.run is not None:
                wandb.finish(exit_code=status)


if __name__ == "__main__":
    main()
