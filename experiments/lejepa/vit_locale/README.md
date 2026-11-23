# Compact ViT and LocaLeReg experiment round

## Launch and initial evidence

The Slurm jobs use one A6000, six CPU cores and 32 GiB system RAM each. They request up to 24 hours for training and milestone evaluation. Each job independently gates training on the exact batch-128 GPU preflight and an encoder-only CPU ONNX preflight. There are 58 updates per epoch and 11,600 per run. The preflight records GPU memory, step and end-to-end throughput, and a projected training time before starting epoch 1. The projection excludes milestone evaluation and allocation overhead.

| Recipe | Training job | Downstream job |
|---|---:|---:|
| ResNet-9 SIGReg matched | 210533 | 210544 |
| ResNet-9 LocaLeReg | 210534 | 210545 |
| ViT-Tiny/8 SIGReg | 210535 | 210546 |
| ViT-Tiny/8 LocaLeReg | 210536 | 210547 |
| Exact-architecture random ViT | | 210548 |
| Exact-architecture random ResNet-9 | | 210549 |

Historical class-disjoint job **210537** completed. Across 12 seed-fixed 15/15-class partitions, complementary accuracy rankings had mean Spearman **0.732** (SD 0.084). Selecting by accuracy on one side incurred mean regret **2.08 percentage points** on the other (SD 1.52, maximum 5.03). Macro-accuracy ranking correlation averaged 0.747, with mean macro regret of 2.56 points. The analysis reuses fixed stratified challenge folds and fits independent official ridge probes for each subset. The labeled data have already informed model selection. Challenge metadata identifies class IDs and provides no domain field, so the study uses random class partitions.

CPU validation job **210539** reported 10 passed and eight skipped. The random ViT CPU test passed exact input and output signature, self-contained graph, and PyTorch parity for multiple batch sizes. It produced **18,078,051 bytes (17.24 MiB)**, SHA256 `9ef34a498ecd9db34637fb5d3c162126a384df2510943ce056e2e30378e1fb7d`. Median one-thread CPU latency on the test node was **18.43 ms** for batch 1 and **69.77 ms** for batch 4. Initial test allocation 210538 detected symbolic output-width metadata after parity passed. The exporter now specifies the fixed width and rechecks the resulting graph.

The consolidated report is queued as **210550** after the downstream jobs. Bulk outputs are under `experiment_outputs/next-round/vit-locale`, linked to the established NBU scratch directory. Dataset archives and the existing historical pooled caches are reused. Training outputs contain the resumable latest checkpoint, plus strictly loadable encoder-only archives and challenge probe results at epochs 25, 50, 100, 150 and 200.

## Recipe and upstream provenance

Pinned reference commit **771361c18d37e65df3dc188761ffb26751ce4e37**. The adaptation uses the Euclidean k-means and ball characteristic-function code from `src/losses.py`, with attribution in [LICENSE](LICENSE) and [NOTICE](NOTICE). The reference README, MINIMAL.md, experiments guide, timm encoder, loss configs and Imagenette and matched-control configurations were consulted. [Pinned LocaLeJEPA source](https://github.com/alessioborgi/LocaLeJEPA/tree/771361c18d37e65df3dc188761ffb26751ce4e37)

Upstream's stabilized Imagenette comparison uses LR 0.001, ten warmup epochs, clipping at 1.0, AdamW decay 0.05 and a cosine schedule with a peak/1000 floor. The published configuration uses 64 images per partitioning step and four accumulated steps. Its K=4 and K=2 arms use lambda 0.1, while MINIMAL uses K=4, lambda 0.05 and 256 images per step. The K=2 finding for orientation on the torus task supplies task-specific evidence. The challenge configuration uses K=4 as a prespecified compromise with 128 images per step and the upstream minimum of four per neighborhood. The matched-optimizer controls informed the common challenge LR and clipping. The challenge cosine and AdamW decay of 0.0001 follow our own baseline infrastructure.

All arms use seed 42, random initialization, original augmentations, two 96px global and two 48px local crops, and the original challenge image-only SSL loader. ResNet-9 uses max2. ViT uses its final normalized CLS token. Both ViT arms share the same timm architecture with 4,514,112 encoder parameters, patch size 8, width 192, three heads, ten blocks and MLP ratio four. Bicubic position interpolation is expressed as a fixed linear map for deterministic gradients.

The inherited 512-dimensional projector and global-view invariance targets are shared. SIGReg uses `invariance + 0.02 * SIGReg` with the existing flattened-view statistic. LocaLeReg uses `0.90 * invariance + 0.10 * LocaLeReg`. It clusters the detached per-image mean of the two global projections and assigns the same neighborhood to every crop of that image. The centered statistic operates independently per view with 256 sketch directions and the covariance-matched uniform-ball radius. Neighborhoods with fewer than four images are skipped and kept neighborhoods are averaged uniformly. If every neighborhood is too small, the whole batch receives per-view centered BallReg. The upstream Imagenette config averages all views for assignments and uses a 16-dimensional projector. The challenge comparisons are matched-optimization recipe comparisons with objective-specific loss scaling and layout.

## Evaluation and diagnostics

The ViT readout sweep contains CLS, final patch mean, final patch mean + max, final patch mean + max + population std, CLS + those three statistics, spatial max2 and means concatenated from blocks 3, 5, 8 and 10. Every patch readout uses the same token normalization convention. External probes use a bounded native, final-statistical and multiscale subset. CIFAR-100 retains the established label budgets on native and statistical readouts. CLEVR uses the pinned 3,500-image protocol and evaluates only those images. Global evaluation caches pooled float32 embeddings. Pet retains only the two dense layers needed by its established frozen linear probe.

ViT spatial probes use blocks 5 and 10. Each 96px input yields a 12×12 grid of patch tokens. Synthetic correspondence uses the established 192px transforms. ViT requires overlapping visible 8×8 patch anchors and retains globally contextual token descriptors with interpolated absolute positions. Its overlap policy measures patch anchors, while the CNN policy measures full theoretical receptive fields. The synthetic metrics and Pet segmentation scores have separate interpretations.

The report records per-step LR, raw and weighted loss components, gradient norms and occupancy distributions. Epoch samples record embedding variance, norms, RankMe and centered covariance spectra. Post-hoc PCA, pairwise distances and cluster purity use frozen encoder embeddings. The training neighborhoods instead use batch-local projected embeddings. Variance and rank diagnose collapse and are interpreted alongside task metrics.

## Monitoring

```bash
squeue -u "$USER" -o '%.12i %.30j %.10T %.12M %R'
sacct -j 210533,210534,210535,210536,210537,210539,210544,210545,210546,210547,210548,210549,210550 -X -o JobID,JobName,State,Elapsed,ExitCode
tail -f experiment_outputs/next-round/vit-locale/vit-tiny-p8-localereg-200-210536.log
```

Use `preflight.json`, `progress.json`, `metrics/metrics.csv`, `embedding_spectra.jsonl` and `resources.json` within each run. A preempted allocation can be resubmitted with the same recipe and directory, which restarts at `last.ckpt` or continues pending milestone evaluation.
