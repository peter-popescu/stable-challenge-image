# Shared challenge and shift evaluation

[Results and exact Table 2 entries](RESULTS.md)

This evaluates frozen ONNX encoders with Pascal's original `shift_score.py` at `b029ef19c123f6ff3a8aca855fcba0335ff6744e`. The worktree also supplies the original `challenge_score.py`, `evaluate.py`, domain map and lockfile. The evaluation uses the official 7,500-row challenge parquet and selects the 750 labeled examples in file order. The ONNX runtime uses CPU. The runner reuses the existing repository environment, with the evaluator's numerical and image dependencies at the versions in Pascal's lockfile. The actual version record is included with the results.

C averages three domains, with equal weight for in-domain ridge leave-one-out and the same 20 seeded 10-shot episodes. S applies that complete protocol independently to each shifted copy, then averages seven scores with equal weights, excluding clean. Shifts are Gaussian noise (standard deviations 0.05 and 0.10), Gaussian blur (radii 1 and 2), bilinear down/up sampling (48 and 32 px), and JPEG (quality 20). The scorer uses Pascal's ImageNet normalization, class-to-domain mapping, and zero shift and episode seeds. Relative drop is `(C - S) / C`. These are development-image diagnostics. Probe fits use challenge training labels; the frozen encoders already saw these images during SSL.

Pascal's SwAV comparison in section 4.5 uses the same seven conditions and repeat-fit C/S definitions. The comparison pairs seeds 0, 1, 2, 4 and 5 at 800 epochs. Its published means are rounded, and its reported uncertainty is paired training-seed standard error. See [SwAV evidence](evidence/swav-paired.json) and the [original study](https://github.com/peter-popescu/stable-challenge-image/blob/b029ef19c123f6ff3a8aca855fcba0335ff6744e/SWAV-SUMMARY.md#45-degraded-training-crops). The LeJEPA and Patrick comparisons have one training seed per endpoint. Chris is handling DINO's separate evaluation. The two LeJEPA training configurations differ only in the degradation-probability field, absent for clean and 0.30 for the degraded run. The two clean readouts came from distinct checkpoint containers at update 23,200. All 120 frozen-backbone state entries are exactly equal. [Configuration comparison](evidence/lejepa-matched-config.json) · [Readout checkpoint identity](evidence/clean-readout-identity.json)

## Reproduce on Hydra

Use one CPU allocation with four parallel evaluator steps. Large or transient files live at the output path. The verified archive paths and file hashes are in [models.tsv](models.tsv). To use a different storage layout with the same bytes, supply alternate roots or edit the path column. The data digest gate protects the split. The runner skips an existing model result only if the evaluator commit, ONNX digest and parquet digest match its sidecar. `UV_BIN` can point to a different copy of `uv`. The repository's existing Python environment at `.venv` must have the versions recorded in the result JSON and the normal LeJEPA export dependencies.

```bash
repo="$(git rev-parse --show-toplevel)"
pascal="$repo/.pytest_cache/pascal-shift-evaluator"
storage=/nbu/people/ppopescu/stable-challenge-image-next-round
handoff=/nbu/people/averma59/ssl-encoders-handoff
out="$storage/shared-shift-b029ef1"

git worktree add --detach "$pascal" b029ef19c123f6ff3a8aca855fcba0335ff6744e
mkdir -p "$out"
sbatch --parsable --output="$out/slurm-%j.log" \
  "$repo/experiments/lejepa/shared_shift/run.sh" "$repo" "$pascal" "$storage" "$handoff" "$out"

# After the Slurm job finishes.
python3 "$repo/experiments/lejepa/shared_shift/summarize.py" \
  "$out" "$repo/experiments/lejepa/shared_shift/results" --job-id JOB_ID
```

The Slurm steps invoke the unmodified CLI directly with `uv run --offline --locked --no-sync shift_score.py MODEL --data PARQUET --out JSON`. The older Patrick summary quotes rounded C/S values for `fin-dl-s0` zoom/flip. Its stated source branch has the same scoring source files. The run uses the verified existing zoom/flip ONNX and recovers full-precision scores and every condition's domain and probe components. Runtime parity tests verify that the newly exported raw flip readouts are arithmetic averages of the original and reflected native patch means. The hyb1600 mean/max/std readout uses the existing historical pooling implementation and retains the same original patch mean in its first 192 columns.

## Patrick's historical ablations for Table 2

The [archived evidence](evidence/patrick-archived.json) records checkpoints, training arguments, scores, and the source paths/hashes. Here L is the challenge's single all-image local LOO and F is fixed five-fold accuracy (600 fit/150 query per fold). Both use the official 750 labeled training images. C is a separate composite. All contrasts in this table use seed 0. Other seeds exist for the 1,600-epoch pure MAE and the 400-epoch hybrid individually, so there is no multi-seed paired estimate for these rows.

| Suggested entry | Native patch-mean L before → after | F before → after | Qualification |
| --- | --- | --- | --- |
| Longer training, pure MAE 400→1600 | 54.13→60.00, **+5.87 L** | 53.87→59.33, +5.47 F | Separate cosine schedules with 20 vs 40 warmup epochs. Both pure recipes omit jitter and grayscale. |
| Longer training, hybrid 400→1600 | 70.00→79.60, **+9.60 L** | 71.47→80.67, +9.20 F | Separate schedules with 20 vs 40 warmup epochs. Two global crops and matching augmentation settings. |
| Objective recipe, photometric pure MAE→hybrid at 400 epochs | 53.33→70.00, **+16.67 L** | 53.47→71.47, **+18.00 F** | Matches jitter and grayscale probabilities. The hybrid adds joint-embedding losses and uses two global crops instead of one, including two reconstruction views. |
| Objective recipe, pure MAE→hybrid at 1600 epochs | 60.00→79.60, **+19.60 L** | 59.33→80.67, +21.33 F | The hybrid adds the joint term, a second view, jitter and grayscale. |
| Joint-only ViT→hybrid at 1600 epochs | 78.13→79.60, **+1.47 L** | 78.13→80.67, +2.53 F | Same two global views and photometric settings. Reconstruction weight goes 0→1 and the joint term coefficient goes 1→0.3. |
| Add photometric augmentation, pure MAE at 400 epochs | 54.13→53.33, **−0.80 L** | 53.87→53.47, −0.40 F | Jitter 0→0.8 and grayscale 0→0.2 jointly. For a row labeled “photometric off,” reverse the sign. |
| Fixed hybrid 1600, mean→mean/max/std | 79.60→79.20, **−0.40 L** | 80.67→79.33, −1.33 F | 192→576 active features. See current C/S results separately. |

The handoff contains no clean 1,200-epoch hybrid with the same two local crops. `hyb-w03-e1600` and `fin-dl-s0` share seed 0, ViT-Tiny/8 (depth 10, width 192, three heads), the four-layer 256-wide MAE decoder, 75% masking, per-patch target normalization, batch 256, peak/min LR 0.001/0.00001 and 40 warmup epochs. They share AdamW weight decay 0.05, mixed precision, two 96-pixel global crops (area 0.2–1), flip, jitter 0.8, grayscale 0.2, and the weights 1.0 for MAE and 0.3 for LeJEPA with inner SIGReg weight 0.02, projector 1024/256 and 1,024 slices. Their native inference is single-view PatchMean over 144 final normalized patch tokens, with CLS removed and 192 active dimensions. The later run changes the duration and cosine horizon from 1,600 to 1,200 epochs, adds two 48-pixel crops (area 0.05–0.3) to the LeJEPA term, and adds 0.30-probability degradation on views. The locals change the invariance averaging and the examples passed to SIGReg. The later args explicitly record zero 90-degree rotations. MAE still reconstructs global views only. Degradation is applied after the photometric transforms and before normalization, with equally likely noise (standard deviation 0.02–0.10), blur (sigma 0.5–2.0), or down/up sampling (scale 0.33–0.75). JPEG does not occur in that training recipe. Output directories and source revisions also differ. The saved clean 1,600-epoch hybrid's epoch-1200 monitoring LOO comes from the longer schedule and supplies no matched clean ONNX.

## Retain K as a separate diagnostic

The matched LeJEPA GAP result under the existing fixed clean-probe corruption diagnostic is **49.80→73.43% K (+23.63 pp)**. Its original global LOO is **74.27→74.00% L (−0.27 pp)**. K uses the same clean-trained five-fold probes on every shifted copy. It equally averages eight conditions (two each of noise, blur, resampling, and JPEG) at the established levels, which differ from Pascal's seven. The [archived K evidence](evidence/lejepa-fixed-k.json) retains the complete per-condition GAP data and the checkpoint, split and policy hashes.
