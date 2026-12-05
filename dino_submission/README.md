# DINO training submission

A compact reproduction of the recipe used for the **69.53% online submission**:
DINO self-distillation, a randomly initialized width-40 ResNet-18, KoLeo,
student-only noise/blur, and a frozen average+maximum pooling readout. The winning
configuration is enabled by default; no preset flag is required. This ZIP contains training/evaluation
code, not pretrained weights, images, cached results, or experiment campaigns.

## Files

* `train.py`: configuration, encoder, DINO adaptation, image views, training,
  optional monitoring, checkpoint loading, and validated ONNX export.
* `evaluate.py`: the challenge's ridge/LOO mathematics, plus optional held-out
  support/query evaluation and per-class/macro metrics.
* `train.sbatch`: single-GPU Oscar launcher, one task and six CPU cores.
* `pyproject.toml`, `uv.lock`: the original locked experiment environment.
* `README.md`: this guide.

## Setup and train

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Obtain the official challenge
parquet separately and put it at `data/train.parquet`, or pass another path.
The training loader immediately selects the image column; labels are never
passed to the SSL objective or used to choose augmentations/samples.

```bash
uv sync --locked --python 3.12
uv run train.py --data data/train.parquet --output runs/best
```

On a CUDA GPU the default precision is `16-mixed`; on CPU it is `32-true`. The Linux
x86_64 lock configuration selects CUDA 12.6 PyTorch wheels, matching the Oscar
driver compatibility used in the experiments. Do not replace them with a
different CUDA build merely to install a newer default wheel.

Optional W&B logging requires your own login; no account, entity, or credential
is embedded. Without `--wandb`, logging is local CSV only.

```bash
uv run train.py --data data/train.parquet --output runs/best \
  --wandb --wandb-project dino-experiment --wandb-name dino-best
```

Oscar, from this extracted package directory:

```bash
sbatch --constraint=l40s train.sbatch --data data/train.parquet
```

The batch file requests 1 GPU, 6 CPU cores, 32 GiB and 5 hours. The completed
reference run took approximately 3 hours 2 minutes. Walltime is a resource request,
not a runtime guarantee. Four data-loader workers plus two main threads
match the CPU request. For Hydra, override the partition with `--partition=gpus`
and use its available GPU features. An existing environment can instead run
`python train.py` directly if it contains the locked dependencies.

## Default configuration

| Component | Setting |
| --- | --- |
| Backbone |ResNet-18 BasicBlocks; 2/2/2/2 blocks; channels 40/80/160/320|
| Small-image stem |3×3 convolution, stride 1, no initial max-pool|
| Initialization |Random; no external/pretrained weights|
| Training pooling |Global average, 320 features|
| Optimizer |AdamW, LR 0.0015, weight decay 0.01; bias/norm parameters excluded from decay|
| Duration |500 epochs; 500-epoch schedule|
| LR schedule |Linear warmup over the first 10% of steps, then cosine decay|
| Batch / seed |64 / 42|
| Teacher |EMA of student encoder and head; momentum 0.996 → 1|
| Projection head |1024 hidden, 128 bottleneck, 4096 normalized prototypes|
| Teacher temperature |0.04 → 0.07 over 30 epochs; centering momentum 0.9|
| Prototype freeze / gradient clipping |First epoch / norm 3|
| KoLeo |Weight 0.05, on normalized student encoder features from the first global view|
| Views |Two 96px globals, two 48px locals|
| Crop area |Global 0.4–1.0; local 0.05–0.4; aspect ratio 3/4–4/3; bicubic resize|
| Flip / color / gray |Horizontal flip 0.5; color jitter 0.8; grayscale 0.2|
| Color strengths |Brightness/contrast 0.4; saturation 0.2; hue 0.1|
| Blur |9×9, sigma 0.1–2.0; probabilities 1.0/0.1/0.5 for global 1/global 2/local|
| Solarization |Second global only, probability 0.2, threshold 128|
| Extra student corruption |Probability 0.3 per image/view; 3×3 Gaussian blur sigma 0.5, then RGB Gaussian noise std 0.02; clamp [0,1] and renormalize|
| Corruption timing / placement |Constant from epoch 0; student global and local views only; teacher unchanged|
| Export |EMA teacher, 96px, concatenated mean 320 + max 320 → 640 features, padded to 1024|

The teacher receives only global views; the student receives global and local
views. The library computes DINO cross-entropy across different-view pairs.
KoLeo is added to that objective; it does not use semantic labels. Floating
teacher state follows EMA, while integer BatchNorm counters are copied exactly.
The centering buffer is explicitly checkpointed. The projection head is removed
for evaluation. Average–max pooling adds no encoder parameters; the default
encoder has 4,365,480 parameters and its FP32 export is approximately 16.66 MiB.

## Outputs, evaluation and resume

`runs/best/` contains `config.json` with data/model hashes and library versions,
local CSV logs, `checkpoints/last.ckpt`, and the **final** `model.onnx`. The final
export is validated against PyTorch at batches 1/2/3, checks zero padding, and
enforces the 20 MiB size cap. It accepts already ImageNet-normalized FP32 input
`[B,3,96,96]` and returns FP32 `[B,1024]`. It performs no duplicate normalization.

```bash
uv run evaluate.py runs/best/model.onnx --data data/train.parquet --out evaluation.json
uv run train.py --resume runs/best/checkpoints/last.ckpt --data data/train.parquet \
  --output runs/continued
uv run train.py --export-checkpoint runs/best/checkpoints/last.ckpt --output runs/exported
```

Resume restores saved model configuration, center, EMA state, and optimizer/scheduler
state. Training data must have the same SHA256. A run already at its epoch limit
does not train more; an intentional duration extension uses `--epochs`, within the
saved schedule horizon. Other configuration changes require a fresh run. Export
also accepts the supported original wide/small ResNet best-run checkpoints with
normalized prototypes, including jobs 9188109 and 10098916; legacy checkpoints are export-only
here. They may lack some training metadata, which cannot be recovered merely by
loading weights. Existing original code/checkpoints are not modified.

For optional monitoring:

```bash
uv run train.py --data data/train.parquet --output runs/monitored \
  --probe-data data/train.parquet --probe-every 5
uv run train.py --data data/holdout-v1/train.parquet --output runs/holdout \
  --probe-data data/holdout-v1/holdout.parquet \
  --probe-support-data data/holdout-v1/train.parquet --probe-every 5
uv run evaluate.py runs/holdout/model.onnx --data data/holdout-v1/holdout.parquet \
  --support-data data/holdout-v1/train.parquet
```

Training-image LOO excludes query labels from probe fitting, but the encoder has
seen those images during SSL. Held-out queries must be excluded from SSL training;
support/query image overlap is rejected. The probe fits standardization and ridge
regularization on support only. Monitoring does not select a checkpoint: the
package always exports the final EMA encoder. Monitoring exports preserve the
training RNG stream. Evaluation is local and never uploads results.

## Optional configuration changes

The default, `--preset online`, and `--preset degraded` all enable the **69.53%**
recipe. Its **student-only** noise + blur intervention uses probability 0.3 per
image/view, 3×3 blur sigma 0.5 followed by Gaussian pixel noise std 0.02 in RGB [0,1],
clamped and renormalized. Original augmentations remain enabled; teacher inputs
are unchanged. `--preset baseline` disables the additional intervention to recover
the previous **68.17%** recipe. Explicit hyperparameter flags override preset values.

| Recipe | Training-image LOO | Online score |
| --- | --- | --- |
| Default: student degradation, full-data job 10098916 |76.67%|69.53%|
| Baseline: no extra degradation, full-data job 9188109 |76.93%|68.17%|

The earlier degradation holdout experiment, job 9988268, reached 79.87% final
accuracy on 149 held-out queries. That is a different protocol and is not the
full-data model represented by the new online score.

```bash
uv run train.py --preset baseline --data data/train.parquet --output runs/baseline
uv run train.py --seed 123 --lr 0.001 --local-crops 6 --output runs/alternative
uv run train.py --epochs 300 --schedule-epochs 500 --output runs/shorter
uv run train.py --help
```

The alternative width-32 encoder is available through `--width 32`. This package
intentionally omits unsuccessful backbone families, grid launchers, ensembles,
SIGReg, masked objectives, normalization campaigns, and inference resizing/flips.
Hyperparameters remain CLI-configurable without adding those experiments back.

## Quick pipeline check

```bash
uv run train.py --data data/train.parquet --output runs/smoke --smoke-test
```

This uses four images, batch 2, two CPU optimization steps and one epoch, retaining
the full backbone/head. It writes a checkpoint and validated ONNX. It is only a
pipeline test and does not reproduce the 500-epoch result. No full 500-epoch run
was repeated when preparing the ZIP. GPU kernels and nondeterminism can change
training outcomes across machines; matching a recipe is not a score guarantee.

Packaging validation covered exact seeded parity with the original implementation
for model weights, augmentations, loss, gradients, teacher updates, and ridge
predictions. An isolated CPU smoke run also exercised held-out monitoring,
checkpoint resume, and ONNX export. The ZIP is a source-code submission;
leaderboard uploads use the resulting `model.onnx` separately.

## Implementation references

* [DINO paper](https://arxiv.org/abs/2104.14294) and [official implementation](https://github.com/facebookresearch/dino).
* DINO method, loss, teacher wrapper, and LR scheduling use the pinned
  [stable-pretraining](https://github.com/galilai-group/stable-pretraining) dependency.
* Residual blocks use [torchvision](https://github.com/pytorch/vision).
* Ridge/LOO evaluation follows the supplied challenge evaluator. Added support/query
  and reporting helpers retain its ridge mathematics.

The 69.53% result is the user's reported online score for the final average–max
export of full-data job 10098916 (W&B run `8ddnpjry`,
`wide-full-data-degraded-student-500ep-seed42`). Its saved W&B configuration was
checked during packaging. The previous average–max export of job 9188109 scored
68.17%; its average-only export scored 64.87%. Training data and trained weights
are distributed separately from this source ZIP.
