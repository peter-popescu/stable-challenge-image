# Cross-track frozen representation evaluation

This directory supports the post-submission analysis for *What Transfers Across Self-Supervised Pipelines Trained on Limited Image Data*. The benchmark suite samples the information available to fixed downstream probes on frozen encoders.

- [Model registry](models.json) and [protocol and artifact audit](REPORT.md)
- [Coverage matrix](paper/coverage.md), [absolute results CSV](paper/results.csv), and [paired differences CSV](paper/comparisons.csv)
- [Initial/final table](paper/initial_final.md), [LaTeX table](paper/initial_final.tex), [absolute appendix](paper/appendix.md), [delta heatmap](paper/delta_heatmap.pdf), and [Section 5 draft](paper/section5.md)

## Execution

Allocation **336433** ran on Hydra and wrote to `/nbu/people/ppopescu/stable-challenge-image-next-round/cross-track`. It reached its eight-hour limit after completing 79 of the 80 phases. The SwAV-final native clean probe completed, and its corruption and class-disjoint probes were interrupted. All 72 PyTorch phases and all six SwAV native external phases completed.

Pascal's ZIP added both SwAV backbones. Allocation **340989** ended in the adapter smoke checks. On its Ampere node, default TF32 convolutions deviated from exact FP32 ONNX output by up to 0.00113. The combined follow-up explicitly uses IEEE FP32 convolution and matmul, matching the precision available on the original RTX 2080 Ti allocation. All four learned adapters passed on the same node with maximum ONNX parity error below 9 × 10⁻⁶.

Chris's DINO handoff identifies the author-selected width-32 300-epoch initial run and width-40 500-epoch final upload. Both are now in the registry. Combined allocation **341701** completed successfully on `gpu2301` in **1:11:41**. All **30** phases closed, covering both DINO endpoints, both SwAV backbones, the remaining SwAV native challenge endpoints and the width-32 random control. Its output is `$output/combined-followup`. The paper directory merges the completed phases with the first allocation's measurements and compatible archives.

```bash
output=/nbu/people/ppopescu/stable-challenge-image-next-round/cross-track
MPLCONFIGDIR="$output/runtime-cache" .venv/bin/python -m experiments.cross_track.report \
  --output "$output/combined-followup" --previous-output "$output"
```

The bounded CPU smoke test uses the three provided sample images and verifies artifact hashes, shapes, and parity where both interfaces are available.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m experiments.cross_track.run --output "$output/combined-followup" --smoke \
  --only dino-initial dino-final swav-initial swav-final random-dino32
```

Use the combined follow-up entry point for an authorized launch or resume. The reusable runner also accepts `--swav-root`, `--tasks`, `--only`, and `--registry`.

```bash
sbatch --job-name=cross-track-followup --partition=gpus --gres=gpu:1 \
  --constraint='rtx_a6000|l40|l40s|titan_rtx|gtx_2080_ti' --exclude=gpu2201 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G --time=06:00:00 \
  --output="$output/combined-followup/slurm-%j.log" experiments/cross_track/followup.sh "$output"
```

The runner uses per-phase locks. Completion records bind the task to the registry row, checkpoint and export digests, and evaluation sources. Resuming skips completed matching phases. Changed provenance requires its own output root. Large outputs and runtime caches live on NBU. The reports use `reused archive` for matched historical metadata and `reused` once the allocation checks cached arrays and results. A missing endpoint stays blank.

## Add a checkpoint

Pass a copy of `models.json` with `--registry PATH`. Supply the artifact's SHA-256, effective native embedding width, readout, and view recipe. A global-only row supplies `onnx` and omits `spec`. A PyTorch row can supply a custom `loader` as `module:function` that accepts the spec and returns a strictly loaded encoder. A custom `spatial_adapter` returns `mid` and `final` NCHW features. Supply `layer_info` containing spatial stride, pixel-edge center offset, and support width. The adapter interface accepts normalized NCHW RGB. [Adapters](adapters.py)

The DINO registry entries show the tensor-only EMA format, width settings, and readouts. Use the same `dino:load_handoff` loader for that manifest format. The original `dino:load_ema` loader also accepts an author-supplied compatible Lightning checkpoint with a documented state key and EMA prefix. Use trusted weights with verified digests and run the original export parity check before queuing probes.
