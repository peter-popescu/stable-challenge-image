# Shared challenge and shift scores for Table 2

Hydra job **348268** completed with exit code 0. All 15 new ONNX variants have a result and matching model, evaluator and parquet hashes. The canonical run directory is `/nbu/people/ppopescu/stable-challenge-image-next-round/shared-shift-b029ef1/`. The original evaluator ran from the detached worktree at `b029ef19c123f6ff3a8aca855fcba0335ff6744e`. The first allocation's Slurm steps inherited its full memory reservation, which serialized the first group. Additional steps within the same allocation processed the remaining models in parallel. The reusable launcher requests memory per evaluator step.

## Table 2 replacement

For LeJEPA's **degraded views: clean** cell use **−0.44 pp C (n = 1)**. For **degraded views: robustness** use **+7.36 pp S (n = 1)**. At one decimal, these are **−0.4 C** and **+7.4 S**. This comparison uses the 400-epoch seed-42 compact ResNet-18 with single-view GAP on both sides. The old eight-condition fixed-clean-probe result remains a separate diagnostic, **49.80→73.43% K (+23.63 pp)**. C uses the composite metric. S refits the probes separately on each shift. K keeps each clean-trained fold probe fixed.

| Track and comparison | C clean → modified | ΔC (pp) | S clean → modified | ΔS (pp) | Relative drop before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| SwAV, matched 800-epoch degradation, five paired seeds | 75.1% → 76.4% | +1.3 ± 0.5 | 63.8% → 73.1% | +9.3 ± 0.3 | 15.05% → 4.32% |
| LeJEPA, matched 400-epoch R18 degradation, seed 42 | 73.57% → 73.14% | −0.44 | 64.30% → 71.67% | +7.36 | 12.60% → 2.01% |
| MAE+SIGReg, native 1,600-epoch hybrid → 1,200-epoch `fin-dl-s0`, seed 0 | 79.26% → 79.69% | +0.43 | 66.30% → 75.84% | +9.54 | 16.35% → 4.83% |
| DINO | — | — | — | — | Chris's evaluation |

Relative drop is `(C − S) / C`. SwAV's relative drops use the rounded group means reported in section 4.5 of Pascal's study. The SwAV uncertainties are standard errors of the paired training-seed differences. LeJEPA and Patrick show single-seed differences. The Patrick comparison also shortens training and changes the cosine horizon and local-view policy. The handoff has no clean 1,200-epoch control with the same two local crops. [SwAV evidence](evidence/swav-paired.json) · [Patrick configurations](evidence/patrick-archived.json)

### Matched LeJEPA by shift and probe

| Shift | Clean training (%) | Degraded training (%) | Difference (pp) |
| --- | ---: | ---: | ---: |
| Gaussian noise, 0.05 | 63.17 | 71.98 | +8.81 |
| Gaussian noise, 0.10 | 54.22 | 70.93 | +16.71 |
| Gaussian blur, radius 1 | 72.75 | 72.93 | +0.18 |
| Gaussian blur, radius 2 | 59.59 | 70.67 | +11.08 |
| Downsample to 48 px | 69.01 | 72.64 | +3.64 |
| Downsample to 32 px | 65.29 | 71.21 | +5.92 |
| JPEG, quality 20 | 66.11 | 71.32 | +5.22 |

| Domain | Clean LOO before → after | Clean 10-shot before → after | Shift LOO before → after | Shift 10-shot before → after |
| --- | ---: | ---: | ---: | ---: |
| EuroSAT | 86.83 → 83.95 | 83.74 → 80.03 | 75.49 → 81.01 | 71.32 → 77.10 |
| Galaxy10 | 62.10 → 66.13 | 56.70 → 64.94 | 59.10 → 66.07 | 51.55 → 63.85 |
| Imagenette | 76.83 → 72.97 | 75.22 → 70.79 | 66.02 → 72.86 | 62.35 → 69.11 |
| Macro average | 75.25 → 74.35 | 71.89 → 71.92 | 66.87 → 73.32 | 61.74 → 70.02 |

Scores are percentages. Deltas use full precision before rounding. The shift columns in the domain table average each probe component over the same seven conditions. The small clean composite change masks clean gains on Galaxy10 and losses on EuroSAT and Imagenette.

### Additional Table 2 entries and controls

| Comparison | ΔC (pp) | ΔS (pp) | Qualification |
| --- | ---: | ---: | --- |
| LeJEPA clean R18 GAP → last-two-stage mean/max | +1.17 | +0.74 | Fixed encoder, 320→960 active features. |
| LeJEPA degraded R18 → matched continuation | −0.05 | +0.30 | Same multiscale readout, 100 extra epochs without the teacher. |
| LeJEPA matched continuation → original distillation | +1.63 | +1.13 | Same single-view multiscale readout. |
| LeJEPA original distillation, single view → raw flip | +0.81 | +0.60 | Fixed encoder. JPEG falls 0.35 pp. |
| LeJEPA original → post-deadline teacher, single view | −1.20 | −0.71 | Same student recipe and inference. |
| LeJEPA original → post-deadline teacher, raw flip | −1.09 | −0.84 | Same student recipe and inference. |
| LeJEPA post-deadline student, single view → raw flip | +0.92 | +0.47 | Fixed encoder. JPEG falls 0.59 pp. |
| MAE+SIGReg `hyb-w03-e1600`, single view → raw flip | −0.05 | +0.05 | Fixed encoder. |
| MAE+SIGReg `fin-dl-s0`, single view → raw flip | −0.33 | +0.08 | Fixed encoder. |
| MAE+SIGReg `fin-dl-s0`, single view → zoom/flip | +0.27 | +1.27 | Fixed encoder. Six views. JPEG contributes a +7.58 pp condition gain. |
| MAE+SIGReg `hyb-w03-e1600`, patch mean → mean/max/std | −1.41 | +0.47 | Fixed encoder, 192→576 active features. Relative drop falls 2.12 pp. |

See [historical duration, objective and photometric rows](README.md#patricks-historical-ablations-for-table-2) for the suggested L and five-fold entries. The earlier “+18” figure describes **five-fold**, while the corresponding **LOO gain is +16.67 pp** for the photometric MAE → hybrid comparison at 400 epochs. The comparison also changes the number of views.

**Suggested text.** Under the same seven-shift protocol, degradation raises mean shift accuracy by 9.3 ± 0.3 points for SwAV across five paired seeds and by 7.36 points for LeJEPA in the matched seed-42 ResNet-18 comparison. LeJEPA's clean composite changes by −0.44 points, and the relative robustness drop falls from 12.60% to 2.01%. The gains span all seven shifts and are largest at noise standard deviation 0.10 and blur radius 2. Patrick's later hybrid gains 9.54 points on the same metric while also changing training duration and its crop policy.

[Full evaluator JSON](results/scores.json) · [Scores and seven shifts](results/scores.csv) · [Domain and probe components](results/components.csv) · [Paired deltas](results/deltas.csv) · [Cross-track comparison](results/cross_track.csv)
