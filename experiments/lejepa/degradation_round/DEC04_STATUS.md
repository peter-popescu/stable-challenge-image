# December 4 submission round

Selection target is Thursday, December 3. All times are Eastern. The run root is
`/nbu/people/ppopescu/stable-challenge-image-next-round/dec04`. Job logs are
`<job-name>-<job-id>.log` in that root. Training and feature extraction use Slurm.
The live SPT viewer for this round listens on `127.0.0.1:4244` on aramis.
Forward local port 4244 to that address through the same SSH route used for
the CNN viewer.

## 69.67% baseline

The same anonymous participant moved from 65.63% on November 21 to 69.67% on
November 24. The 69.67% public submission ID is
`90048bc7ff1585a4a33e3f59a4668bbf188ad13f40493c5c76185e2cf5108d9f`.
The earlier public submission ID equals the 65.63% identifier already in the project
audit. The November 24 upload filename and its file digest still need a receipt or
the uploaded bytes. [November 24 leaderboard snapshot](https://github.com/galilai-group/stable-challenge-image/blob/3eddd12cc472f948b3ffab5fba1c906ede405e63/docs/leaderboard.json).
[November 25 leaderboard snapshot](https://github.com/galilai-group/stable-challenge-image/blob/f1f4f17cbd05217f9ad57fc45c4e138fad00ace9/docs/leaderboard.json).

Slurm **217570** completed the matching degraded R18 run on November 21 under
`../resnet18-degradation-400` relative to the run root. Its launch and resolved
configs exactly match [resnet18-400.json](resnet18-400.json), and the archived
encoder, readout, data adapter, augmentation and degradation sources match the
current versions byte for byte. Seed 42, 400 epochs,
batch 128, FP32, AdamW at 0.003 with weight decay 0.0001, 10-epoch warmup and cosine
decay. Two global 96 px and two local 48 px views use the recorded standard
augmentations, plus independent degradation at probability 0.30 per view. Four
equally likely operations preserve the [original severity ranges](README.md).
The encoder has widths 40/80/160/320, `[2,2,2,2]` blocks, and GAP for training.
SIGReg weight is 0.005 with 1,024 slices.

The 400-epoch checkpoint has 23,200 updates. Both export sidecars identify that same
checkpoint. The existing ONNX files, sidecars, checkpoint and configs were copied
and rehashed under `baseline/` with `SHA256SUMS`. The highest-performing original
local export by five-fold and corruption is final-stage mean/max/std.

| Preserved file in `baseline/` | SHA-256 |
| --- | --- |
| `launch-config.json` | `fca1fd9ed94371111229fe4d7d3711d9a5e69dc7be5f827410418cf1620f3aeb` |
| `resolved.json` | `9819ae4d1ecced88fd4c28b2ab9158132c2737ca17d8acf7fe76e328eb22e5bc` |
| `retained-epoch-399-step-23200.ckpt` | `b1f77e1ea48295b8c7f6684f02d24d49dfb183d576c54de166974a6a9602e7d0` |
| `gap.onnx` | `c22d92395e8359e19a8a27396912fda249638e161b637255b4539e2354b56ff5` |
| `avgmaxstd.onnx` | `acb661e822470418a7b6aed68af79ff62a7e1066648281a956856924b13a187f` |

## Ready for validation feedback

LOO and five-fold use the challenge Ridge probe. Corruption is the equal-weight
mean of eight held-out conditions using the corresponding clean-trained fold
probe. Frozen job **255362** reused the archived GAP, mean/max/std, and all-stage
mean metrics and pooled the new geometries in one pass per condition. The initial
PCA diagnostic fit unwhitened 384-dimensional components on pooled statistics
from all 7,500 original images with the label column excluded. Job **255502**
refit PCA on the 6,750 unlabeled rows and exported it under
`frozen-r18-pca-unlabeled/`. Coarse pooling uses final-stage 2×2 mean
bins with adjacent channels averaged in pairs. Embedding caches contain pooled
vectors. Candidate files passed PyTorch/ONNX parity at batches 1, 3, and 4 and all
six official checks. Exact paths and hashes are in `frozen-r18/exports.json`.

| Readout | Output file | MiB | Clean LOO | Clean five-fold | Clean-trained corruption |
| --- | --- | ---: | ---: | ---: | ---: |
| Last two stages mean/max | `frozen-r18/last_two_avgmax.onnx` | 16.66 | 74.80% | 74.93% | 74.45% |
| Final mean/max/std | `baseline/avgmaxstd.onnx` | 16.66 | 73.73% | 74.53% | 74.03% |
| GAP | `baseline/gap.onnx` | 16.65 | 74.00% | 73.87% | 73.43% |
| All-stage mean | Archived evaluation | — | 74.53% | 74.40% | 73.10% |
| Coarse 2×2 | `frozen-r18/spatial2.onnx` | 16.66 | 72.80% | 72.53% | 71.87% |
| PCA fitted on the 6,750 unlabeled rows | `frozen-r18-pca-unlabeled/pca384.onnx` | 19.31 | 71.07% | 70.40% | 69.32% |

## Thursday shortlist

All seven training jobs and all nine follow-up jobs completed successfully by
Wednesday at 15:02 Eastern. The high-weight distilled R18 is the first choice
on the local evidence. At the same last-two-stage readout, it gained 2.40 pp
LOO, 2.13 pp five-fold, and 1.58 pp mean corruption accuracy over the
continuation control. The p=0.15 run is the strongest undistilled candidate on
mean corruption accuracy. The long run and R9 ensemble offer different
training and readout choices. Hidden-transfer performance remains unmeasured
for these exports.

| Candidate | Verified artifact relative to the run root | MiB | LOO | Five-fold | Mean corruption |
| --- | --- | ---: | ---: | ---: | ---: |
| High-weight distillation | `eval-distill-high/last_two_avgmax.onnx` | 16.66 | 76.27% | 76.53% | 75.98% |
| R18 at p=0.15 | `eval-r18-d15-400/last_two_avgmax.onnx` | 16.66 | 75.87% | 75.20% | 75.50% |
| R18 at 800 epochs, final mean/max/std | `eval-r18-d30-800/avgmaxstd.onnx` | 16.66 | 75.07% | 75.20% | 75.05% |
| Degraded R9 + tuned 400-epoch R9, unit-normalized blocks | `r9-pairs/tuned-400-seed43-unit.onnx` | 18.60 | 77.87% | 76.93% | 69.10% |

The p=0.50 R18 reached 73.17% mean corruption with last-two-stage mean/max.
The low-weight distillation arm reached 75.27% on that same readout. The
best single R9 reached 73.95% with final mean/max/std. The strongest R9 pair
on corruption was the normalized strong-jitter pair at 69.78%. All three
pair exports passed the official checks and were about 18.60 MiB. See each
output's `scores.json` and `exports.json` for the full matrix and hashes.

The leaderboard uses the latest successfully evaluated upload and may refresh
after selection. [Challenge rules](https://github.com/galilai-group/stable-challenge-image/blob/main/CHALLENGE.md).

## Training and follow-up jobs

| Training job | Output suffix | Hypothesis and configuration | Completed (Eastern) | Candidate job |
| --- | --- | --- | --- | --- |
| **255332** | `r18-d30-800` | More optimization at p=0.30, fresh 800-epoch warmup/cosine from initialization | Wed 14:57 | **255388** after 255332 |
| **255333** | `r18-d50-400` | p=0.50 could improve robustness with the same severities and standard augmentation | Wed 02:55 | **255389** after 255333 |
| **255334** | `r18-d15-400` | p=0.15 could preserve more clean detail while learning robustness | Wed 02:21 | **255390** after 255334 |
| **255335** | `r9-d30-400` | R9 with GAP and the degraded R18 recipe could complement prior R9 encoders | Wed 02:03 | **255391** after 255335 |
| **255374** | `teacher` | Cache and calibrate against Patrick’s 1,600-epoch MAE + LeJEPA hybrid | Tue 13:47 | Training dependencies below |
| **255375** | `distill-control` | Continue baseline for 100 epochs at 0.0003 with a fresh five-epoch warmup and cosine | Tue 16:59 | **255392** after 255375 |
| **255376** | `distill-low` | Weight 0.04712, targeting 25% of the LeJEPA gradient at initialization | Tue 17:07 | **255393** after 255376 |
| **255377** | `distill-high` | Weight 0.14137, targeting 75% of the LeJEPA gradient at initialization | Tue 17:08 | **255394** after 255377 |
| **255395** | `r9-pairs` | Compare mean/max blocks of 512 features per encoder, with raw and per-image unit-normalized concatenation | Wed 02:12 | Exports from the same job |

The unlabeled-only PCA job **255502** completed Tuesday at 14:22. The R9
pair sweep depended on training job **255335** and endpoint evaluation **255391**.

The 400-epoch CNN arms monitor official clean LOO and update the recoverable checkpoint
every 100 epochs. The 800-epoch arm does so every 200 epochs. Endpoint jobs use the
actual checkpoint epoch in the output name if a training job ends early. Evaluation
jobs write `scores.json` and `exports.json` under `eval-<run>/`. Full downstream
suites are deferred. Initial CNN timing was roughly two minutes per epoch on RTX
2080 Ti GPUs. Completed (Eastern)s exclude evaluation queue time.

The teacher handoff reports label-free pretraining on the 7,500 training images.
Its `hyb-w03-e1600/encoder.pt` SHA-256 is
`9f7810853db05de32b2f8e8660c93a522e6f46c445f7f104ee52357622a42553`.
Job 255374 completed the handoff checksum check and cached normalized, clean
192-dimensional patch means in source row order. Both distillation arms apply cosine
distance to global student views and keep degradation and the original LeJEPA loss.
`teacher/calibration.json` records eight real-batch loss values and last-stage
backbone gradient norms that set the coefficients. Median losses were 0.04338 for
LeJEPA and 1.05217 for unweighted cosine distance. The respective median gradient
norms were 0.00941 and 0.05026. The prediction head is training-only.

The pair sweep uses the retained tuned clean 200-epoch, strong-jitter 200-epoch,
and tuned 400-epoch R9 checkpoints. The export checks the actual ONNX size and
signature, and the evaluation reuses the degraded R9 endpoint features when present.

## Resources and open items

All primary runs use existing NBU scratch. The launch check showed 55 TiB free on
the shared filesystem and 40 GiB free on the home filesystem. Training saves sparse
recovery checkpoints and candidate evaluation saves pooled features only. ConvStem
ViT remained outside this round.
The CPU regression run **255494** reported 42 passed and eight GPU-only skips.

The remaining provenance item is the November 24 upload receipt or file. Slurm
job **255489** hashed 428 ONNX paths under the repository's experiment outputs and
project NBU archive. No raw file digest equaled the public submission ID. Both
plausible baseline ONNX files remain archived for comparison.

## December 3 evening frozen sweep

### Teacher handoff

The readable handoff at `/nbu/people/averma59/ssl-encoders-handoff` has a
November 19 manifest (SHA-256
`cf26246f6c74e23d74b4415ad692d98dd5b838f0941e59bb06c57a6b6fca8327`).
Its run list includes the previous `hyb-w03-e1600`. The `fin-dl-s0` directory
and manifest entry were absent. The documented source checkout under
`~averma59/stable-challenge-image` returned permission denied. Repository
history, public GitHub and Slack searches, and the course Gmail search yielded
no newer handoff. The reported 0.7996 clean and 0.7711 shift mean are
unverified and use Patrick's reported scoring protocol.

Patrick needs to add the following readable files under
`/nbu/people/averma59/ssl-encoders-handoff/fin-dl-s0/`.

- `encoder.pt` with the native single-view encoder state dict and architecture
  config, plus the loader if its format or readout differs from `load_encoder.py`.
- `args.json` with the resolved 1,200-epoch hybrid training config, including
  the degradation probability, operations, severity ranges and transform order.
- `log.jsonl` for endpoint verification and `model.onnx` with the exact
  reported zoom-flip export.
- Export source and local dependencies under `export/` that define crop rounding and offsets,
  interpolation options, flip placement, embedding normalization and averaging.
  Include the launch/export command, training and export commit(s), and the
  scorer/shift config if changed in the run's `README.md`.
- Add a `fin-dl-s0` entry to the handoff's top-level `manifest.json` with
  the seed, epochs, architecture, SHA-256 digests and reported score protocol.

The previous teacher's native readout is the 192-dimensional mean of the
final LayerNorm patch tokens from a single unaugmented 96×96 input.
Its archived ONNX zero-pads that raw readout and the distillation cache
L2-normalizes it. The archived weight and ONNX hashes match the handoff.
The new teacher's native readout and reported zoom-flip graph require separate
verification. The latter
would be a comparison recipe, while distillation targets would be cached in
native single-view mode in the original 7,500-row order. No training job was
launched. The matched comparison at the last-two-stage mean/max readout remains
continuation control 73.87% LOO / 74.40% five-fold / 74.40% mean corruption and
previous high-weight distillation 76.27% / 76.53% / 75.98%. The prior high-weight
configuration uses 0.14136949240852378 (0.14137 rounded), an independent
100-epoch continuation at LR 0.0003 with five warmup epochs, and the original
degradation-trained R18 weights.

### Protocol and command

One Slurm job runs the fixed 750-row/five-fold protocol and all eight existing
corruption conditions. Each aggregation fits the official Ridge on its clean
representation only. It reuses the R9 pair's original raw blocks and caches
each new view once per model and condition. The R9 pair is the tuned 400-epoch
seed-43 clean partner, the established five-fold leader among the pairs.
Pair modes compare raw or unit view averaging within each encoder followed by
equal unit block norms, and averaging the already unit-block concatenations,
which retains the relative agreement of each encoder across views.

The local zooms crop the central 90, 84 or 78 pixels and resize to 96
(approximately 1.067×, 1.143× and 1.231×). Five-crop uses the 84-pixel center
and four corners. Zoom-out resizes the full image to 84 and applies six pixels
of edge replication on each side. Resizing is bilinear with
`align_corners=False` and without antialias, on the evaluator's ImageNet-normalized
tensor. Each optional horizontal reflection is applied after the crop and
resize. Complementary two-view concatenations use adjacent-channel averaging
within each 960d view to give two 480d blocks. For spatial flip, reverse each
reflected stage map along width, average it elementwise with the original,
then apply the established pooling. This aligns the reflected feature-grid
indices. Strided stages retain their sampling-phase difference. Spatial zoom
warping and Patrick's exact recipe were outside the measured local grid.

The published challenge rules specify a 20 MiB single ONNX file, dynamic
float32 batches, and deterministic CPU evaluation. The published rules and
checker have no explicit ban on deterministic multi-view inference or numeric
inference latency cap. [Challenge rules](https://github.com/galilai-group/stable-challenge-image/blob/main/CHALLENGE.md).

```bash
sbatch --parsable --job-name=dec04-tta --partition=gpus \
  --gres=gpu:geforce_gtx_2080_ti:1 --cpus-per-task=4 --mem=24G --time=02:30:00 \
  --output=experiment_outputs/dec04-tta-%j.log \
  experiments/lejepa/downstream/slurm.sh \
  experiments.lejepa.degradation_round.tta experiment_outputs/dec04-tta
```

Job **291839** ran this configuration after its pending GPU request was
updated from L40S to RTX 2080 Ti. The run root is
`experiment_outputs/dec04-tta/`. Each model's `plan.json` records checkpoint
hashes and exact view configurations. `scores.json` records all conditions and
`exports.json` records exact artifact paths, sizes, hashes and one-thread CPU
timings on the same node for batches of 1, 32 and 256.

### Local results

The sweep scored 131 configurations. Rows labeled original use each encoder's
established readout. Corruption is the equal-weight mean of the eight conditions
with each configuration's clean-trained fold probes.

| Encoder | View aggregation | LOO | Five-fold | Mean corruption |
| --- | --- | ---: | ---: | ---: |
| Original degraded R18/400 | Original | 74.80% | 74.93% | 74.45% |
| Original degraded R18/400 | Original + zoom-out, raw mean | 75.20% | 75.73% | 75.17% |
| Original degraded R18/400 | Original + 78px center crop, unit mean | 74.40% | 76.13% | 73.95% |
| High-weight distilled R18 | Original | 76.27% | 76.53% | 75.98% |
| High-weight distilled R18 | Original + flip, raw mean | 77.73% | 77.47% | 76.92% |
| High-weight distilled R18 | Original + flip, unit mean | 77.33% | 77.60% | 76.70% |
| R18/400 p=0.15 | Original | 75.87% | 75.20% | 75.50% |
| R18/400 p=0.15 | Original + flip, unit mean | 76.80% | 76.53% | 75.73% |
| Degraded R18/800 | Original | 75.07% | 75.20% | 75.05% |
| Degraded R18/800 | Original + zoom-out, concatenated | 76.13% | 76.27% | 75.38% |
| Degraded + clean R9 pair | Original | 77.87% | 76.93% | 69.10% |
| Degraded + clean R9 pair | Original + zoom-out, raw mean per encoder | 77.47% | 78.13% | 69.82% |
| Degraded + clean R9 pair | Original + 90px center crop, unit mean per encoder | 78.13% | 77.87% | 68.27% |

The distilled R18's raw flip average improved **all eight** corruption
conditions by 0.40 to 1.60 pp. Against its own single-view control it gained
1.47 pp LOO, 0.93 pp five-fold and 0.93 pp mean corruption. The four-view
center84 plus original and both flips reached 77.60% five-fold and 76.25%
mean corruption. Five-crop with and without flips lowered mean corruption
on all five encoders, including several variants that gained clean accuracy.
The R9 pair's highest LOO came with a 0.83 pp corruption loss. For its
zoom-out recipe the raw-independent, unit-independent and already-concatenated
unit-block averages gave 69.82%, 69.75% and 69.80% mean corruption. These
differences provide little evidence for a general R9 aggregation order
advantage.

| Encoder | Pooled raw flip LOO / five-fold / corruption | Spatial flip LOO / five-fold / corruption |
| --- | --- | --- |
| Original degraded R18/400 | 74.40 / 75.33 / 74.87% | 74.40 / 75.47 / 74.82% |
| High-weight distilled R18 | 77.73 / 77.47 / 76.92% | 77.60 / 77.47 / 76.82% |
| R18/400 p=0.15 | 75.87 / 76.13 / 75.63% | 76.40 / 75.87 / 75.67% |
| Degraded R18/800 | 75.20 / 75.07 / 74.58% | 75.20 / 74.27 / 74.17% |

Spatial flip improved mean corruption over pooled raw flip by 0.03 pp on
p=0.15 and reduced it for the other three R18s. The strongest spatial model
is the distilled R18. These results did not motivate additional spatial
warping. Per-condition scores for every configuration are in
`experiment_outputs/dec04-tta/scores.json`.

| Distilled R18 corruption | Resize 0.65 | Resize 0.40 | Blur 0.75 | Blur 1.5 | Noise 0.04 | Noise 0.08 | JPEG 55 | JPEG 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw flip mean vs. original (pp) | +0.40 | +0.67 | +0.80 | +0.40 | +1.33 | +1.33 | +1.60 | +0.93 |
| Spatial flip vs. original (pp) | +0.13 | +0.80 | +0.40 | +0.13 | +1.07 | +1.73 | +1.20 | +1.20 |

The probe comparisons reuse the local development set and the established
synthetic corruptions. Hidden-transfer performance remains unmeasured.

### Validated submission shortlist

1. **Distilled R18 raw flip mean** is the robustness pick. It uses the original
   and its reflection with one shared R18 encoder.
2. **Single-view distilled R18** is the lower-latency fallback, at
   `eval-distill-high/last_two_avgmax.onnx` under the December 4 NBU root
   (SHA-256 `36224f66122c49ca3e610902db52b570cbb9f53640387f431e1db852d811ef43`).
3. **R9 pair with zoom-out** is the five-fold leader and an alternate for clean
   performance. It uses one degraded and one clean R9, each shared across its
   two views. Its corruption mean is 7.10 pp below the distilled R18 flip
   average. The spatial R18 export provides a validated comparison artifact.

| New file under `experiment_outputs/dec04-tta/` | Bytes | MiB | SHA-256 |
| --- | ---: | ---: | --- |
| `distill-high/flip-raw.onnx` | 17,469,799 | 16.66 | `cd419ee72623706e1c93e06d72394cd89414c7ed4ca12f5be4b029ebd70ce9d1` |
| `r9-pair/zoom_out-raw.onnx` | 19,510,400 | 18.61 | `6a85f96408a263bb8a417bd9aee355a2b1992e490fb001324e25c770fbc28de5` |
| `distill-high/flip-spatial.onnx` | 17,472,260 | 16.66 | `f4f9a9239e4765cf6cd70377e6352dff0fd0facd319169b42332b257a6147312` |

All three files passed the six official checks and CPU PyTorch/ONNX parity at
batches 1, 2, 3 and 4. Each contains its weights and accepts float32
`[B,3,96,96]` with output `[B,1024]`. The exports stack view batches and call
each encoder once before regrouping by image. Slurm step 291839.3 completed
the exports while the main job timed controls. The additional parity check
matched ONNX to the cached scoring embeddings on the first eight normalized
development rows, with maximum absolute error at most 8.6e-6. Logs and the
`*.real-parity.json` and `*.official.log` sidecars identify the exact files.
The archived baseline's `SHA256SUMS` check passed for all five preserved
files.

### Final CPU timings and job status

Slurm job **291839** completed in **1:27:10** with exit code **0:0**. The
final `exports.json` contains all five controls and three candidates. Each
timing is the median of repeated runs with one ONNX Runtime CPU thread on
gpu2002 (Intel Xeon Bronze 3106), in milliseconds per image. Timings use
normalized development images and include all view transformations and
aggregation. All eight exports produced finite `[256,1024]` output and
matched the first image's batch-one embedding within parity tolerance.

| Export | Batch 1 | Batch 32 | Batch 256 |
| --- | ---: | ---: | ---: |
| Original degraded R18/400, single view | 176.2 | 175.9 | 180.2 |
| Distilled R18, single view | 176.1 | 175.7 | 176.1 |
| R18/400 p=0.15, single view | 175.9 | 175.7 | 176.1 |
| Degraded R18/800, single view | 176.2 | 175.8 | 176.3 |
| Degraded + clean R9 pair, single view | 406.8 | 407.1 | 428.0 |
| Distilled R18, raw flip mean | 354.7 | 354.4 | 359.1 |
| Distilled R18, spatial flip | 355.6 | 355.5 | 366.4 |
| Degraded + clean R9 pair, raw zoom-out mean | 813.5 | 815.7 | 854.5 |

At batch 256, raw flip costs 2.04× the distilled single-view export for a
0.93 pp mean corruption gain. Spatial flip costs 2.08× and scores 0.10 pp
below raw flip on mean corruption at the same five-fold accuracy. The R9
zoom-out costs 2.00× its own control and 2.38× the distilled raw-flip
export. It gains 0.67 pp five-fold over the distilled raw-flip export,
with 7.10 pp lower mean corruption.

The bounded timing step **291839.4** also completed successfully. Its
separate `timing-worker-*.json` records repeated batches of 1 and 32 and
one timed 256-image pass. The bounded benchmark is now the default in
`tta.py`. The table uses the original job's sequential, repeated-batch
measurements for the matched comparisons. After completion, all eight file
sizes and SHA-256 digests matched the final manifest, and all three new
exports matched `experiment_outputs/dec04-tta/SHA256SUMS`.
