# Final image challenge code submission

**72.17% official leaderboard score** for participant `b85015f252a3f917`, submitted December 4, 2026 at 1:09:34 p.m. Eastern. The archive reconstructs the training and export procedure for the reported `flip-raw.onnx` upload. The public submission record and byte-level artifact evidence are in [PROVENANCE.md](PROVENANCE.md).

## Final model

The compact ResNet-18 uses widths 40/80/160/320, two BasicBlocks per stage, a 3×3 stride-1 stem, and no classifier. It has **4,365,480 encoder parameters** and exports to **17,469,799 bytes (16.66 MiB)**. The model concatenates spatial mean and max from stage 3 (320 features) and stage 4 (640 features). It embeds the original and its horizontal flip in a single concatenated batch and averages the two raw 960-dimensional vectors. The exporter adds 64 zero columns. The graph accepts ImageNet-normalized float32 RGB `[B,3,96,96]` and emits float32 `[B,1024]` with dynamic batch.

Raw flip uses two encoder passes per image, approximately 3.91 billion convolution multiply–accumulates, excluding pooling and other elementwise operations. Archived single-thread ONNX Runtime medians on an Intel Xeon Bronze 3106 were 354.7, 354.4 and 359.1 ms per image at batches 1, 32 and 256, respectively.

| Evaluation of the final readout | Accuracy |
| --- | ---: |
| Local clean ridge leave-one-out | 77.73% |
| Local clean five-fold | 77.47% |
| Local mean over eight held-out corruption conditions, with clean-trained fold probes | 76.92% |
| Official leaderboard | 72.17% |

Local probes use the 750 labelled development rows. The [export evidence](evidence/flip-raw.json) records the exact fold digest, corruption severities and per-condition scores.

## Training recipes

**Teacher.** Patrick Verma’s `hyb-w03-e1600` uses a randomly initialized timm ViT, 96px input, 8px patches, width 192, ten blocks, three heads and no classifier. The native output is the mean of the 144 final LayerNorm patch tokens, excluding CLS. The training-only MAE uses unstructured 75% masking, visible-token encoding and a width-256, four-block, eight-head decoder with masked-patch MSE on per-patch-normalized pixel targets. The two MAE losses are averaged. The unmasked embeddings feed a 192→1024→1024→256 projector with BatchNorm and ReLU between linear layers. The full loss is `1.0 × MAE + 0.3 × (view-center MSE + 0.02 × SIGReg)`, using 1024 sliced Epps–Pulley projections in FP32. Training uses two independent 96px bicubic resized crops (area 0.2–1.0), flips at p=0.5, color jitter at p=0.8 with magnitudes (0.4, 0.4, 0.2, 0.1), and grayscale at p=0.2. AdamW uses betas (0.9, 0.95) and weight decay 0.05 on eligible matrices. Batch size is 256 with 29 steps per epoch, seed 0 and CUDA FP16 AMP. Learning rate warms up linearly for 40 epochs to 0.001, then decays by step-wise cosine to 0.00001 over 1,600 epochs. [Resolved teacher arguments](configs/teacher.json)

**Student.** The compact R18 trains from random initialization with GAP and stable-pretraining LeJEPA. The loss is view-center MSE plus `0.005 × SIGReg` with 1024 slices. The projected global views set the center and both global and local views contribute to invariance. There are two 96px crops (area 0.6–1.0) and two 48px crops (area 0.3–0.6). Crop aspect ratio is 0.9–1.1. Horizontal flip, jitter and grayscale precede degradation. Each view independently receives one equally likely operation with probability 0.30. Resolution scale 0.35–0.75 uses BOX downsampling then bilinear upsampling. Other operations are Gaussian blur radius 0.5–1.5 pixels, Gaussian noise sigma 0.02–0.08 of pixel range, and JPEG quality 25–65 with 4:2:0 subsampling. Degradation runs on PIL RGB before tensor conversion and ImageNet normalization. The student uses batch 128, 58 updates per epoch with drop-last, seed 42, FP32, AdamW at 0.003 with weight decay 0.0001, and a 10-epoch linear warmup followed by epoch-wise cosine decay over 400 epochs. [Resolved student configuration](configs/student.json)

**Distillation.** Load the 400-epoch student’s complete LeJEPA method state. Use a fresh optimizer and schedule for 100 epochs, learning rate 0.0003 and five warmup epochs, keeping the student’s views, degradation and SSL loss. Cache the teacher’s L2-normalized clean 192-feature embeddings in parquet row order using the original TinyViT adapter. The training-only 320→192 linear head predicts those targets from both global student GAP embeddings. Add `0.14136949240852378 × (1 − mean cosine similarity)` to the student loss. The original coefficient came from eight augmented batches and the last-stage gradient norms. The supplied config uses that coefficient directly. [Resolved distillation configuration](configs/distill-high.json) · [Calibration evidence](evidence/calibration.json)

## Reproduce

Run commands from the archive root. Use Python 3.12 and uv. The original lock matches the archived student environments and pins the teacher’s timm, PyTorch and stable-pretraining source dependencies. The historical student runs used PyTorch 2.14.1+cu130. Run the training and full caching steps in a GPU allocation, through Slurm on Brown’s shared system.

```bash
uv sync --locked --python 3.12
export DATA="$PWD/data/train.parquet"             # set to your copy of the challenge data
export RUN="$PWD/runs"
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export SPT_CACHE_DIR="$XDG_CACHE_HOME/stable-pretraining"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum "$DATA"
```

Obtain the official [training parquet](https://drive.google.com/file/d/1QRi4DL_S6CGoeSS2rhdEA1ujJMOLdMQF/view?usp=sharing) separately. Its expected SHA-256 is `a5da94e1e90b6c62ce325706c8e9046bb3bd94231a621754d6eb76952fe367e4`. All 7,500 training rows are used without labels in either objective. The tiny bundled `data/sample.parquet` is for the official validator. Use fresh output directories for a from-scratch run. The teacher resumes automatically if the output already has a `last.pt`.

```bash
# 1. Teacher pretraining. The cache consumes teacher/encoder.pt.
uv run --no-sync python -m teacher.mae_train --config configs/teacher.json \
  --data "$DATA" --out "$RUN/teacher"

# 2. Student pretraining. The continuation consumes the retained 400-epoch checkpoint.
uv run --no-sync python -m experiments.lejepa.main --config configs/student.json \
  --data "$DATA" --output "$RUN/student" --accelerator gpu --retain-every 100

# 3. Cache the teacher targets. Keep the .npy and its adjacent .json together.
uv run --no-sync python -m experiments.lejepa.degradation_round.distillation \
  --data "$DATA" --teacher "$RUN/teacher/encoder.pt" --output "$RUN/targets"

# 4. Fine-tune with the recorded high weight. The export consumes checkpoints/last.ckpt.
uv run --no-sync python -m experiments.lejepa.main --config configs/distill-high.json \
  --data "$DATA" --output "$RUN/distill-high" --accelerator gpu \
  --initialize "$RUN/student/checkpoints/retained-epoch-399-step-23200.ckpt" \
  --teacher-cache "$RUN/targets/teacher-targets.npy" --checkpoint-every 100 --probe-every 100

# 5–6. Build last-two-stage mean/max pooling and export raw flip averaging.
uv run --no-sync python export_final.py --checkpoint "$RUN/distill-high/checkpoints/last.ckpt" \
  --output "$RUN/export/flip-raw.onnx"

# 7. Check the resulting model with the official validator.
uv run --no-sync python test_submission.py "$RUN/export/flip-raw.onnx"
```

The teacher also writes `last.pt`, `args.json`, `log.jsonl`, and initial and final teacher ONNX files. The student writes periodic Lightning recovery checkpoints and resolved metadata. The distillation endpoint is `epoch=99-step=5800.ckpt`. Exact historical intermediate hashes are listed in [PROVENANCE.md](PROVENANCE.md). For re-export from archived weights, give `export_final.py` the archived distillation checkpoint and a fresh output path. Load trusted checkpoints only. The archived runs document a reproducible procedure. Fresh runs may produce different bytes because of GPU kernels, math libraries, hardware, and RNG state after interruptions.

The bundled regression tests use the [official example ONNX](https://github.com/galilai-group/stable-challenge-image/blob/main/example_submission/model.onnx) as a fixture. Set `CHALLENGE_EXAMPLE_ONNX` to its local path and run `uv run --no-sync python -m pytest -q`.

## Credits

Patrick Verma implemented the teacher trainer. Pascal Seitz’s degraded-view SwAV experiments motivated the student degradation recipe. Peter Popescu implemented this recipe and the student, distillation and export runs, using the compact ResNet design from Chris Butulis’s DINO work. The challenge team supplies the data adapter, export helper and validator. Dependency notices are under `licenses/`.
