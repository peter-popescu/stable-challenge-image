# Cross-track frozen representation evaluation

This directory supports the post-submission analysis for *What Transfers Across Self-Supervised Pipelines Trained on Limited Image Data*. The benchmark suite samples the information available to fixed downstream probes on frozen encoders.

- [Model registry](models.json) and [protocol and artifact audit](REPORT.md)
- [Coverage matrix](paper/coverage.md), [absolute results CSV](paper/results.csv), and [paired differences CSV](paper/comparisons.csv)
- [Initial/final table](paper/initial_final.md), [LaTeX table](paper/initial_final.tex), [absolute appendix](paper/appendix.md), [delta heatmap](paper/delta_heatmap.pdf), and [Section 5 draft](paper/section5.md)

## Execution

Allocation **336433** runs on Hydra and writes to `/nbu/people/ppopescu/stable-challenge-image-next-round/cross-track`. The ONNX-only and PyTorch groups run in parallel inside this one allocation, each with four CPU threads and access to the allocated GPU. Each group evaluates DTD and CLEVR-light first, followed by CIFAR-100, challenge probes, spatial diagnostics, and Pet. Recoverable task errors have their own phase records. The repository contains a results snapshot. A report step in allocation 336433 refreshes the NBU paper directory as phases close.

```bash
output=/nbu/people/ppopescu/stable-challenge-image-next-round/cross-track
squeue -j 336433
sacct -j 336433 -X --format=JobID,State,Elapsed,ExitCode,NodeList
tail -n 30 "$output/slurm-336433.log" "$output/onnx-336433.log"
MPLCONFIGDIR="$output/runtime-cache" .venv/bin/python -m experiments.cross_track.report --output "$output"
```

From the repository root, the bounded CPU smoke test uses the three provided sample images and verifies artifact hashes, shapes, and parity where both interfaces are available.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m experiments.cross_track.run --output "$output" --smoke \
  --only swav-initial swav-final lejepa-initial lejepa-final mae-initial mae-final
```

The command below is the one-allocation launch or resume interface for any authorized follow-up. Set `--swav-root` to the directory containing the two SCP'd originals, which defaults to the current repository. The names and expected digests are in the registry. `--tasks dtd clevr cifar100 challenge spatial pet` takes a subset or reordered list.

```bash
sbatch --job-name=cross-track --partition=gpus --gres=gpu:1 \
  --constraint='rtx_a6000|l40|l40s|titan_rtx|gtx_2080_ti' \
  --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=08:00:00 \
  --output="$output/slurm-%j.log" experiments/cross_track/slurm.sh "$output" \
  --swav-root "$PWD" --only swav-initial swav-final lejepa-initial lejepa-final \
  mae-initial mae-final mae-long lejepa-clean-r18 lejepa-degraded-r18 \
  lejepa-continuation lejepa-post-deadline random-resnet9 random-resnet18 random-vit
```

The runner uses per-phase locks. Completion records bind the task to the registry row, checkpoint and export digests, and evaluation sources. Resuming skips completed matching phases. Changed provenance requires its own output root. Large outputs and runtime caches live on NBU. The reports use `reused archive` for matched historical metadata and `reused` once the new allocation checks cached arrays and results. A missing endpoint stays blank.

## Add a checkpoint

Pass a copy of `models.json` with `--registry PATH`. Supply the artifact's SHA-256, effective native embedding width, readout, and view recipe. A global-only row supplies `onnx` and omits `spec`. A PyTorch row can supply a custom `loader` as `module:function` that accepts the spec and returns a strictly loaded encoder. A custom `spatial_adapter` returns `mid` and `final` NCHW features. Supply `layer_info` containing spatial stride, pixel-edge center offset, and support width. The adapter interface accepts normalized NCHW RGB. [Adapters](adapters.py)

For DINO-500 use `backbone: resnet18`, `loader: experiments.cross_track.dino:load_ema`, and `readout: avgmax`. For an author-confirmed original ViT-Tiny/8 checkpoint, reuse the handoff ViT spatial adapter and layer info with the DINO EMA loader and CLS readout. Use the confirmed checkpoint and matching export for a parity check before queuing any probe. The loader expects trusted files and strictly matching EMA keys. Set `prefix` and `state_key` when a trusted author provides a different documented checkpoint schema.
