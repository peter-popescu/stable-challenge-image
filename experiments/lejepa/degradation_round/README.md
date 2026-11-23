# Degradation-augmented compact ResNet-18 LeJEPA

Pascal reported that d0.3 raised clean accuracy from 75.43% to 76.46% and
the clean-and-corrupted average from 63.86% to 73.33%. The November 20 fetch
found Pascal's SwAV branch at `e99eac9`. Searches of the fetched branch
contents and reachable source history did not find the d0.3 implementation or
the corruption protocol. This experiment uses an independently specified
policy and evaluation suite.

## Training policy

Each of the two 96 px global views and two 48 px local views independently has
a 30% chance of receiving one operation. The four operations are equally likely
conditional on application, giving each an unconditional probability of 7.5%.
Apply the operation to PIL RGB after the existing crop, flips and photometric
transforms, before tensor conversion and ImageNet normalization.

| Operation | Severity | Implementation |
|---|---|---|
| Resolution loss | Uniform scale 0.35–0.75 | Round both scaled dimensions to the nearest pixel. Use Pillow BOX downsampling and bilinear upsampling to the view size. |
| Blur | Uniform radius 0.5–1.5 px | Pillow Gaussian blur |
| Noise | Uniform sigma 0.02–0.08 of the pixel range | Independent additive Gaussian noise per pixel and channel. Round and clip to uint8. |
| JPEG | Uniform integer quality 25–65 inclusive | RGB round trip through JPEG with 4:2:0 chroma subsampling |

[The config](resnet18-400.json) matches the successful 400-epoch seed-42
control plus `degradation_probability=0.3`. The compact backbone uses
stage widths 40/80/160/320, global average pooling, batch 128, FP32, AdamW
with LR 0.003 and weight decay 0.0001, and 10 warmup epochs before cosine
decay. The existing LeJEPA projector, loss, SIGReg weight 0.005 and 1,024 slices
are reused. The job starts fresh and keeps full checkpoints at completed epochs
100, 200, 300 and 400. Checkpoint names use zero-based epoch indices.

## Evaluation

Both 400-epoch checkpoints use the same challenge fold manifest for Ridge
five-fold and macro accuracy, LOO, few-shot, retrieval and clustering. The
three readouts are native GAP, final mean/max/std, and concatenated means from
all four stages. The external protocol uses clean DTD, CIFAR-100 and
CLEVR-light, plus Oxford-IIIT Pet segmentation, local RGB regression and
challenge correspondence. Report these results separately from the corruption
suite when interpreting ordinary transfer.

Corruptions are applied after resizing the RGB development image to 96 px and
before normalization. Test two fixed levels per operation: resolution scales
0.65/0.40, blur radii 0.75/1.5, noise sigmas 0.04/0.08 and JPEG qualities 55/30.
Both models use the same folds and noise realization from CPU seed
`42 + original_row_id`. Fit each clean Ridge on clean training-fold embeddings
and reuse it to score every corrupted held-out fold. Fit one separate Ridge per
corruption and severity on corrupted training-fold embeddings and score the
corresponding corrupted held-out fold. Save both sets of predictions and
report an equal-weight average across the eight corrupted conditions. Clean
results are reported separately. These corruption families overlap training.

Export native GAP and the best readout by clean five-fold accuracy, deduplicated.
Apply the existing ONNX shape, graph, size and CPU checks and official submission
validator. External test outcomes do not select exports.

## Execution

Slurm job **217570** uses one GPU, four CPUs, 24 GiB host RAM and a 24-hour limit.
The allocation first checks matched configuration, data and folds, then runs
six real augmented full-batch GPU optimizer steps and the official ONNX
preflight. Training starts in a fresh process. Evaluation follows training in
the same allocation.

The run directory is
`/nbu/people/ppopescu/stable-challenge-image-next-round/resnet18-degradation-400`.
The adjacent Slurm log is `r18-degrade-400-217570.log`. The run writes
`launch-config.json`, `preflight.json`, `resolved.json`, and
`evaluation/REPORT.md` with a machine-readable comparison and per-phase results.

The exact-batch preflight passed on the NVIDIA TITAN RTX in `gpu2001`.
It measured 8.32 GiB peak allocated and 8.91 GiB peak reserved out of 23.47 GiB,
with a 1.88 s median batch step and 58 updates per epoch. The 16.66 MiB model
passed ONNX parity and all six official checks.
