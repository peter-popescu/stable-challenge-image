Accuracy in %. Comparisons use their own controls. ± is paired seed SD. For degradation, GAP clean→corrupted is 49.80→73.43%; corrupted→corrupted is 69.37→73.72%. See master CSV for per-condition robustness and external probes. SADL was retrospective; no SADL training was performed.

| Category | Comparison | Control(s) | Treatment(s) | Local LOO | Five-fold | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Optimization | LR + SIGReg tuning | original-200-seed42@200/max2, baseline-200-seed43@200/max2, baseline-200-seed44@200/max2 | tuned-200-seed42@200/max2, winner-200-seed43@200/max2, winner-200-seed44@200/max2 | 68.44 → 71.69 (+3.24 ± 1.31 pp) | 69.47 → 72.27 (+2.80 ± 0.58 pp) | 3 paired seeds |
| Crops | Smaller local crops | tuned-200-seed42@200/max2 | crop-200-seed42@200/max2 | 72.40 → 68.40 (-4.00 pp) | 73.07 → 68.53 (-4.53 pp) | 1 seed |
| Crops | Six local views | tuned-200-seed42@200/max2 | resnet9-more-views-200-seed42@200/max2 | 72.40 → 71.07 (-1.33 pp) | 73.07 → 72.67 (-0.40 pp) | 1 seed, view mix |
| Crops | Two full-resolution views | tuned-200-seed42@200/max2 | resnet9-full-resolution-200@200/max2 | 72.40 → 60.00 (-12.40 pp) | 73.07 → 59.47 (-13.60 pp) | 1 seed, recipe |
| Photometric | Remove photometric aug. | tuned-200-seed42@200/max2 | resnet9-no-photometric-200@200/max2 | 72.40 → 51.33 (-21.07 pp) | 73.07 → 52.27 (-20.80 pp) | 1 seed |
| Architecture | R9 → compact R18 | tuned-200-seed42@200/max2 | resnet18-tuned-200-seed42@200/gap | 72.40 → 73.47 (+1.07 pp) | 73.07 → 72.93 (-0.13 pp) | 1 seed, recipe |
| Duration | R18 200 → 400 epochs | resnet18-tuned-200-seed42@200/gap | resnet18-tuned-400-seed42@400/gap | 73.47 → 74.27 (+0.80 pp) | 72.93 → 74.40 (+1.47 pp) | 1 seed, schedules |
| Frozen pooling | R18 GAP → multiscale | resnet18-tuned-400-seed42@400/gap | resnet18-tuned-400-seed42@400/last_two_avgmax | 74.27 → 76.13 (+1.87 pp) | 74.40 → 76.27 (+1.87 pp) | same encoder |
| Degradation | Train with degradations | resnet18-tuned-400-seed42@400/gap | resnet18-degradation-400@400/gap | 74.27 → 74.00 (-0.27 pp) | 74.40 → 73.87 (-0.53 pp) | 1 seed, clean |
| Photometric | Stronger jitter | tuned-200-seed42@200/max2 | jitter-200-seed42@200/max2 | 72.40 → 72.13 (-0.27 pp) | 73.07 → 72.80 (-0.27 pp) | 1 seed |
| Pooling during training | R9 statistical training vs frozen statistics | tuned-200-seed42@200/avgmaxstd | statpool-200-seed42@200/avgmaxstd | 74.67 → 74.67 (+0.00 pp) | 74.13 → 73.20 (-0.93 pp) | 1 seed |
| Frozen pooling | R18 GAP → final statistics | resnet18-tuned-400-seed42@400/gap | resnet18-tuned-400-seed42@400/avgmaxstd | 74.27 → 76.13 (+1.87 pp) | 74.40 → 75.73 (+1.33 pp) | same encoder |
| Objective | R9 LocaLeReg | resnet9-sigreg-matched-200@200/max2 | resnet9-localereg-200@200/max2 | 68.27 → 67.73 (-0.53 pp) | 68.67 → 67.47 (-1.20 pp) | 1 seed |
| Objective | ViT LocaLeReg | vit-tiny-p8-sigreg-200@200/cls | vit-tiny-p8-localereg-200@200/cls | 61.73 → 61.60 (-0.13 pp) | 61.73 → 60.80 (-0.93 pp) | 1 seed |
| Objective | R9 masked reconstruction | tuned-200-seed42@200/max2 | resnet9-reconstruction-200@200/max2 | 72.40 → 70.40 (-2.00 pp) | 73.07 → 70.67 (-2.40 pp) | 1 seed |
| Architecture | Small ViT vs matched-recipe R9 | resnet9-sigreg-matched-200@200/max2 | vit-tiny-p8-sigreg-200@200/cls | 68.27 → 61.73 (-6.53 pp) | 68.67 → 61.73 (-6.93 pp) | 1 seed, recipe |
| ViT transfer | Patrick control → multicrop | lejepa-only@400/gap | vit-multicrop@400/gap | 69.33 → 71.07 (+1.73 pp) | 69.87 → 70.80 (+0.93 pp) | 1 seed, recipe |
| ViT transfer | Patrick control → moderate | lejepa-only@400/gap | vit-moderate@400/gap | 69.33 → 65.20 (-4.13 pp) | 69.87 → 64.40 (-5.47 pp) | 1 seed, recipe |
| ViT transfer | Multicrop strong → moderate | vit-multicrop@400/gap | vit-multicrop-moderate@400/gap | 71.07 → 70.80 (-0.27 pp) | 70.80 → 71.47 (+0.67 pp) | 1 seed |
| Duration | Original R9 200 → 400 epochs | original-200-seed42@200/max2 | resnet9-original-400-seed42@400/max2 | 68.40 → 71.07 (+2.67 pp) | 70.00 → 71.47 (+1.47 pp) | 1 seed, schedules |
| Duration | Tuned R9 seed 43, 200 → 400 | winner-200-seed43@200/max2 | tuned-400-seed43@400/max2 | 70.93 → 73.47 (+2.53 pp) | 72.00 → 76.00 (+4.00 pp) | 1 seed, schedules |
| Duration | R18 400 → 1600 epochs | resnet18-tuned-400-seed42@400/gap | resnet18-tuned-1600@1600/gap | 74.27 → 75.33 (+1.07 pp) | 74.40 → 75.33 (+0.93 pp) | 1 seed, schedules |
| Duration | Multicrop ViT 400 → 1600 epochs | vit-multicrop@400/gap | vit-multicrop-1600@1600/gap | 71.07 → 73.20 (+2.13 pp) | 70.80 → 74.13 (+3.33 pp) | 1 seed, schedules |
| Ensemble | jitter-200-seed42++statpool-200-seed42 | jitter-200-seed42@200/avgmax, statpool-200-seed42@200/avgmax | jitter-200-seed42++statpool-200-seed42@0/concat avgmax + avgmax | 74.67 → 76.00 (+1.33 pp) | 74.93 → 76.13 (+1.20 pp) | Best component per metric |
| Ensemble | jitter-200-seed42++tuned-400-seed43 | jitter-200-seed42@200/avgmax, tuned-400-seed43@400/avgmax | jitter-200-seed42++tuned-400-seed43@0/concat avgmax + avgmax | 75.73 → 76.40 (+0.67 pp) | 75.87 → 76.40 (+0.53 pp) | Best component per metric |
| Ensemble | lejepa-only-e1600++jitter-200-seed42 | lejepa-only-e1600@1600/gap, jitter-200-seed42@200/avgmax | lejepa-only-e1600++jitter-200-seed42@0/concat gap + avgmax | 78.13 → 79.20 (+1.07 pp) | 78.13 → 80.40 (+2.27 pp) | Best component per metric |
| Ensemble | lejepa-only-e1600++resnet18-tuned-400-seed42 | lejepa-only-e1600@1600/gap, resnet18-tuned-400-seed42@400/avgmax | lejepa-only-e1600++resnet18-tuned-400-seed42@0/concat gap + avgmax | 78.13 → 77.87 (-0.27 pp) | 78.13 → 78.27 (+0.13 pp) | Best component per metric |
| Ensemble | lejepa-only-e1600++tuned-400-seed43 | lejepa-only-e1600@1600/gap, tuned-400-seed43@400/avgmax | lejepa-only-e1600++tuned-400-seed43@0/concat gap + avgmax | 78.13 → 78.53 (+0.40 pp) | 78.13 → 79.07 (+0.93 pp) | Best component per metric |
| Ensemble | original-200-seed42++jitter-200-seed42 | original-200-seed42@200/avgmax, jitter-200-seed42@200/avgmax | original-200-seed42++jitter-200-seed42@0/concat avgmax + avgmax | 74.67 → 75.20 (+0.53 pp) | 74.93 → 75.47 (+0.53 pp) | Best component per metric |
| Ensemble | original-200-seed42++statpool-200-seed42 | original-200-seed42@200/avgmax, statpool-200-seed42@200/avgmax | original-200-seed42++statpool-200-seed42@0/concat avgmax + avgmax | 74.13 → 73.73 (-0.40 pp) | 73.73 → 74.13 (+0.40 pp) | Best component per metric |
| Ensemble | original-200-seed42++tuned-400-seed43 | original-200-seed42@200/avgmax, tuned-400-seed43@400/avgmax | original-200-seed42++tuned-400-seed43@0/concat avgmax + avgmax | 75.73 → 76.00 (+0.27 pp) | 75.87 → 75.73 (-0.13 pp) | Best component per metric |
| Ensemble | tuned-200-seed42++tuned-200-seed42 | tuned-200-seed42@200/avgmax, tuned-200-seed42@200/avgmax | tuned-200-seed42++tuned-200-seed42@0/concat avgmax + avgmax | 74.00 → 74.00 (+0.00 pp) | 72.93 → 72.93 (+0.00 pp) | Best component per metric |
| Ensemble | tuned-200-seed43++tuned-200-seed44 | winner-200-seed43@200/avgmax, winner-200-seed44@200/avgmax | tuned-200-seed43++tuned-200-seed44@0/concat avgmax + avgmax | 72.67 → 73.33 (+0.67 pp) | 72.53 → 74.67 (+2.13 pp) | Best component per metric |
