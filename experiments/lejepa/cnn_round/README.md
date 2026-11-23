# CNN LeJEPA follow-up and Patrick checkpoint evaluation

## Configurations

All CNN training uses seed 42, the existing challenge SSL data, FP32, AdamW with LR 0.003 and decay 0.0001, 10 warmup epochs, 1024 SIGReg slices and weight 0.005. Monitoring uses the existing LeJEPA embedding spectra, loss and resource logs. FP32 preserves the compact ResNet-18 control's precision and schedule behavior. Historical A6000 epoch timings project roughly 21 training hours for 1600 epochs, excluding evaluation and queue time.

| Arm | Differences from the historical control | Training jobs | Endpoint evaluation |
|---|---|---|---|
| [No photometric augmentation](resnet9-no-photometric-200.json) | Zero probability of jitter and grayscale. The moderate-jitter and strong-jitter controls are the completed seed-42 augmentation study arms. | 215795 → 216361 (archive) | 216366 |
| [Full-resolution views](resnet9-full-resolution-200.json) | Two 96 px views, area [0.2, 1.0], aspect [0.75, 1.3333], moderate jitter and grayscale. Equal residual terms around their joint mean. | 216363 | 216367 |
| [Compact ResNet-18 1600](resnet18-tuned-1600.json) | Copy of the seed-42 GAP 400-epoch optimization recipe with a 1600-epoch cosine. Milestones every 200 epochs. Allocations stop at 800 and 1600 under the same planned cosine. | 215797 → 216364 → 216365 | 216368 |
| [Masked reconstruction](resnet9-reconstruction-200.json) | Existing unmasked LeJEPA recipe plus a masked reconstruction auxiliary on both global views. | 215799 → 216362 (archive) | 216369 |

The full-resolution arm targets batch 256. With drop-last this gives 29 updates per epoch, 5,800 total, and 512 projected samples per SIGReg calculation. The four-view control at batch 128 uses 58 updates, 11,600 total, and the same 512 projected samples per update. Every residual in the new arm has weight 1/2 and both views contribute to the center. The control assigns weight 1/4 to each of two global and two local residuals. Only the globals contribute to the center. With the same number of images consumed per epoch, the full-resolution arm processes 80% as many encoder input pixels per epoch and 1.6× as many per update. Its view distribution, update count, BN statistics, and crop and aspect distributions all change. It is a view-recipe comparison. Batch 128 is allowed only if batch 256 fails the GPU memory preflight. If exercised, the fallback will yield 256 projected samples and 58 updates per epoch. The preflight report will record why.

## Reconstruction and validation

Patrick’s [ResNet-9 implementation](https://github.com/peter-popescu/stable-challenge-image/blob/8a27e818558defa1d2cde106c488165ef60b8f27/mim_resnet.py#L73-L150) supplies the dense masking and pixel-shuffle reference. Both global views in our auxiliary receive separate random masks of 108 out of 144 8×8 patches. The masked input is zero-filled in normalized image space. A 1×1 convolution projects the final feature grid to 192 channels per location and pixel shuffle reconstructs the image. MSE is averaged over masked patches of the same global augmentation after within-patch pixel normalization. The masked passes update separate BN running means, variances, and counters. BN affine parameters and the rest of the backbone are shared with the unmasked pass. Compact checkpoints and exports retain the backbone with its unmasked BN state.

The exact-batch preflight uses six optimizer steps on augmented challenge images. For reconstruction it measures individual losses and their encoder gradient norms on the first three batches, checks exact disabled-path initialization, loss and gradient parity, tests that masked BN updates leave unmasked buffers intact, and checks finite, nonzero gradient flow to the shared encoder and auxiliary head. The training weight targets one-quarter of the median initial LeJEPA encoder gradient norm, bounded by [0.01, 0.3]. The resolved coefficient is fixed for training and recorded in the NBU run configuration. Export and the official validator run before training. A failed check blocks its own arm.

## Storage and jobs

NBU output root is `/nbu/people/ppopescu/stable-challenge-image-next-round/cnn-round`. Training keeps one rolling resumable checkpoint plus encoder-only milestones. Intermediate ResNet-18 evaluation uses the native readout and fixed challenge folds. Endpoint jobs use the existing challenge, color, correspondence, Pet, DTD, CIFAR-100 and CLEVR-light suite and validate native and statistical ONNX exports. Only task-required Pet maps and pooled external embeddings are persisted. The existing datasets are used offline.

- CPU regression checks **215820** and dependency-repair checks **216371**. The optional early GPU preflight allocation **215826** timed out. Each training allocation checks its own recipe and device before starting.
- Patrick’s native ONNX parity and common challenge probes **215809**, GPU evaluation batches **215805–215808**, early report **215821**, and consolidated report **215822** completed. Results refer directly to the handoff.
- CNN endpoint report **216370** waits for all four replacement evaluations to reach a terminal state. New success-dependent jobs cancel if their prerequisites fail.

The original no-photometric, reconstruction and ResNet-18 jobs completed epoch 200 and saved 11,600 updates each. The archive step misinterpreted Lightning’s fit-end epoch index. The repaired runner checks the loop’s processed epoch count against optimizer steps and preserves the saved epoch-200 encoder weights. ResNet-18 resumes with optimizer and scheduler state. Future rolling saves use one epoch checkpoint and a `last.ckpt` symlink. The original full-resolution job failed in augmentation validation before training. The original blocked continuations, evaluations and CNN report were canceled. The previous run plans remain in each NBU run directory as `plan.before-dependency-repair.json`.

```bash
root=/nbu/people/ppopescu/stable-challenge-image-next-round/cnn-round
squeue -u "$USER" -o '%.12i %.30j %.10T %.10M %R'
sacct -j 216361,216362,216363,216364,216365,216366,216367,216368,216369,216370,216371 -X -o JobID,JobName,State,Elapsed,ExitCode
tail -f "$root/logs/cnn-full-resolution-216363.log"
tail -f "$root/logs/r18-1600-resume-a-216364.log"
```

Per-arm `preflight.json`, `config.json`, `progress.json`, `resources.json`, `embedding_spectra.jsonl` and milestone `training_metrics.csv` capture the actual settings, device, elapsed time and losses. The handoff report is generated at `patrick/REPORT.md`, and the CNN comparison at `downstream/REPORT.md`.

The CNN round has its own loopback SPT dashboard on `aramis:4243`. It scans the NBU root directly because the viewer on port 4242 only scans `experiment_outputs` and skips directory symlinks. The CNN Logs tab reads the original Slurm logs through per-run `.out` links. From your computer, forward port 4243 with the same SSH route as the historical dashboard.

```bash
ssh -N -J ppopescu@fastx-cluster.cs.brown.edu -L 4243:127.0.0.1:4243 ppopescu@aramis.cs.brown.edu
```

Open `http://localhost:4243`. The repository-local tmux socket for this viewer is `experiment_outputs/dashboard/cnn-tmux.sock` and its log is `experiment_outputs/dashboard/cnn-server.log`.
