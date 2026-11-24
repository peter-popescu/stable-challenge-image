# Source inventory and coverage

| Study | Primary artifact or index |
| --- | --- |
| Original R9 and sweeps | `experiment_outputs/lejepa-resnet9-seed42-retry/cross_validation/results.json`, `experiment_outputs/sweeps/lejepa-lr-sigreg-seed42/{comparison.csv,continued-200/comparison.json}` |
| Seed repeats and training duration | `experiment_outputs/{seed-repeats/baseline-vs-tuned,milestone-evaluation/epoch150-vs200,duration/tuned-seed43-400}`, `experiment_outputs/next-round/training` |
| Crop, color jitter and more views | `experiment_outputs/augmentation-study/seed42-200-diversity-retry/comparison.csv`, `experiment_outputs/next-round/training/resnet9-more-views-200` |
| Frozen pooling, trained statistics, architectures and ensemble controls | `experiment_outputs/{backbone-pooling,green-area/statpool,next-round/frozen,next-round/final-frozen}` |
| Challenge, external and spatial results | `experiment_outputs/next-round/{performance_matrix.csv,spatial_matrix.json,external/final_external_matrix.csv}`, `experiment_outputs/green-area/downstream/performance_matrix.csv` |
| LocaLeReg and CLS ViTs | `NBU/vit-locale` |
| CNN ablations and long R18 | `NBU/cnn-round/{downstream/comparison.json,resnet18-tuned-1600,offline-ensemble/results.json}` |
| Patrick-recipe ViT experiments and long R18 readout comparisons | `NBU/vit-transfer/{comparison.json,vit-multicrop-1600,resnet18-milestones}` |
| Degradation and corruption protocols | `NBU/resnet18-degradation-400/evaluation/comparison.json` |
| SADL and class energies | `NBU/sadl/{metrics.csv,class-energy}` and [repository reports](../experiments/lejepa/sadl/REPORT.md) |
| Historical submissions | [Submission notes](../experiments/lejepa/SUBMISSIONS.md), `experiment_outputs/submissions`, `docs/leaderboard.json` |

NBU is `/nbu/people/ppopescu/stable-challenge-image-next-round`. The `home-offload` trees are already visible through the repository's experiment-output symlinks. Resolved configs, manifests, native and frozen results, resource summaries, and archived checkpoint records provided the evidence. The catalog keeps raw source paths even where a historical path now requires the adjacent archive sidecar.

The first original R9 directory without the `-retry` suffix is an incomplete attempt. The local-min50 archive contains preparation configs and a plan, with no completed metrics found. The optional more-views preparation has a completed counterpart in the later next-round training tree. SADL replay, class-conditional energies and synthetic preflight checks were performed. SADL training was never performed. Controls and intermediate milestones are cataloged where scored. Patrick's hybrid runs, Pascal's SwAV and other methods belong to their respective contributions. The checked-in leaderboard snapshot has zero rows.

Some historical files retain score evidence without a standalone export, exact timing record, or recoverable checkpoint path. Metadata gaps remain visible. No missing metric was estimated. Historical submission identifiers are retained independently of local SHA-256 values.
