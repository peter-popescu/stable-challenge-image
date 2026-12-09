# Cross-track frozen representation evaluation

This directory supports the post-submission analysis for *What Transfers Across Self-Supervised Pipelines Trained on Limited Image Data*. The benchmark suite samples the information available to fixed downstream probes on frozen encoders.

- [Model registry](models.json) and [protocol and artifact audit](REPORT.md)
- [Coverage matrix](paper/coverage.md), [absolute results CSV](paper/results.csv), and [paired differences CSV](paper/comparisons.csv)
- [Initial/final table](paper/initial_final.md), [LaTeX table](paper/initial_final.tex), [absolute appendix](paper/appendix.md), [delta heatmap](paper/delta_heatmap.pdf), and [Section 5 draft](paper/section5.md)

## Execution

Allocation **336433** ran on Hydra and wrote to `/nbu/people/ppopescu/stable-challenge-image-next-round/cross-track`. It reached its eight-hour limit after completing 79 of the 80 phases. The SwAV-final native clean probe completed, and its corruption and class-disjoint probes were interrupted. All 72 PyTorch phases and all six SwAV native external phases completed.

Pascal's ZIP added both SwAV backbones. Follow-up allocation **340989** uses the same benchmark plans and writes separate markers under `$output/swav-followup`. It fills common GAP, single-view FC, Pet and correspondence, and finishes the final native challenge phase. Completed original native results retain their original markers. The batch script regenerates the merged tables in `$output/swav-followup/paper` at exit.

```bash
output=/nbu/people/ppopescu/stable-challenge-image-next-round/cross-track
squeue -j 340989
sacct -j 336433 -X --format=JobID,State,Elapsed,ExitCode,NodeList
tail -n 30 "$output/swav-followup/slurm-340989.log"
MPLCONFIGDIR="$output/runtime-cache" .venv/bin/python -m experiments.cross_track.report \
  --output "$output/swav-followup" --previous-output "$output"
```

From the repository root, the bounded CPU smoke test uses the three provided sample images and verifies artifact hashes, shapes, and parity where both interfaces are available.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m experiments.cross_track.run --output "$output/swav-followup" --smoke \
  --only swav-initial swav-final lejepa-initial lejepa-final mae-initial mae-final
```

The command below is the SwAV follow-up launch or resume interface. The two ONNX originals default to the current repository. The reusable runner also accepts `--swav-root`, `--tasks`, `--only`, and `--registry`.

```bash
sbatch --job-name=cross-track-swav --partition=gpus --gres=gpu:1 \
  --constraint='rtx_a6000|l40|l40s|titan_rtx|gtx_2080_ti' \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --time=06:00:00 \
  --output="$output/swav-followup/slurm-%j.log" experiments/cross_track/swav_followup.sh "$output"
```

The runner uses per-phase locks. Completion records bind the task to the registry row, checkpoint and export digests, and evaluation sources. Resuming skips completed matching phases. Changed provenance requires its own output root. Large outputs and runtime caches live on NBU. The reports use `reused archive` for matched historical metadata and `reused` once the new allocation checks cached arrays and results. A missing endpoint stays blank.

## Add a checkpoint

Pass a copy of `models.json` with `--registry PATH`. Supply the artifact's SHA-256, effective native embedding width, readout, and view recipe. A global-only row supplies `onnx` and omits `spec`. A PyTorch row can supply a custom `loader` as `module:function` that accepts the spec and returns a strictly loaded encoder. A custom `spatial_adapter` returns `mid` and `final` NCHW features. Supply `layer_info` containing spatial stride, pixel-edge center offset, and support width. The adapter interface accepts normalized NCHW RGB. [Adapters](adapters.py)

For DINO-500 use `backbone: resnet18`, `loader: experiments.cross_track.dino:load_ema`, and `readout: avgmax`. For an author-confirmed original ViT-Tiny/8 checkpoint, reuse the handoff ViT spatial adapter and layer info with the DINO EMA loader and CLS readout. Use the confirmed checkpoint and matching export for a parity check before queuing any probe. The loader expects trusted files and strictly matching EMA keys. Set `prefix` and `state_key` when a trusted author provides a different documented checkpoint schema.
