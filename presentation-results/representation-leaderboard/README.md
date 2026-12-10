# Do downstream evaluations predict hidden leaderboard performance?

This is an exploratory historical analysis of provisional local-candidate associations. The public leaderboard IDs and scores are verified. The exact uploaded readouts remain unverified. Use the [four-track report](../../experiments/cross_track/REPORT.md) for the paper's main analysis.

The balanced downstream score had **weaker rank agreement than local LOO or five-fold accuracy** on the five submissions with full coverage. Mid-layer geometry and Pet segmentation captured an ordering that the local probes missed, including within ResNet-9. Those layer-specific results are exploratory candidates for follow-up.

## Rank agreement

All rows use reported leaderboard accuracy. The CSV reports Spearman ρ, Kendall τ-b and Pearson r for every metric, with matched and missing models by name.

| Metric | All matched ρ (n) | τ-b | Pearson r | ρ without R18/800 | ρ within R9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local LOO | +.66 (6) | +.60 | +.70 | +.40 | −.20 |
| Local five-fold | +.54 (6) | +.47 | +.63 | +.20 | −.20 |
| Local macro | +.66 (6) | +.60 | +.70 | +.40 | −.20 |
| Balanced downstream score | −.50 (5) | −.40 | −.34 | −.50 | −.80 |
| Mid geometric PCK | +1.00 (5) | +1.00 | +.94 | +1.00 | +1.00 |
| Mid Pet mIoU | +.90 (5) | +.80 | +.83 | +.90 | +1.00 |
| Final Pet mIoU | −.10 (5) | .00 | −.62 | −.10 | +.80 |
| Retrieval mAP | +.30 (5) | +.20 | +.58 | +.30 | −.40 |
| DTD | −.40 (5) | −.40 | −.06 | −.40 | −1.00 |
| CLEVR distance | −.72 (5) | −.53 | −.57 | −.72 | −.63 |
| Final photometric PCK | −.80 (5) | −.60 | −.63 | −.80 | −.80 |

- **Local probe agreement mostly comes from the architecture comparison.** The two ResNet-18 candidates are the top two by leaderboard score. The original ResNet-9 has the highest ResNet-9 leaderboard score and the lowest local LOO and five-fold accuracy. Dropping that submission raises pooled LOO ρ from +.66 to +1.00. Class-disjoint accuracy, five-shot, 5-NN and retrieval each give ρ = +.30 pooled and −.40 within ResNet-9.
- **The spatial results depend on layer and transform.** Mid-layer geometric PCK, rotation PCK and flip PCK each agree perfectly with the five observed ranks, including every single-submission omission. Mid Pet ranges from +.80 to +1.00 under the same omissions. Mid photometric PCK gives ρ = −.90. The correspondence test uses 32 images, and valid sites depend on architecture-specific receptive fields. The exact agreements are retrospective results among many related metrics.
- **The balanced score ranked the five covered submissions worse than both local probes.** On that common cohort, ρ is −.50 for the balanced score, +.40 for LOO and +.20 for five-fold. Including both spatial layers yields the same aggregate rank agreement. The primary aggregate ranges from −.80 to .00 after omitting each covered submission. Strong-jitter ranks first on the primary aggregate and last on the leaderboard.
- **Diagnostic coverage is sparse.** Pooled singular-value effective rank gives ρ = +.40 on the four ResNet-9s. Common-input SADL excitation gives −.50 on three candidates and uses native GAP for R18/400. The between/within energy ratio gives +.10 on five and −.80 within ResNet-9. Raw within-class energy gives +.90 on five. Corruption has one matched candidate, R18/400, with 52.35% clean-trained accuracy across eight corruptions and a 23.38-point drop from clean. Its leaderboard correlation is undefined.

## Broader experiment catalog

The primary panel uses one terminal checkpoint and the native readout per trained run (30 runs). A fixed max2 ResNet-9 panel covers 18 runs, and the CSV also provides four ResNet-18 avgmaxstd runs. Cells use pairwise complete observations under the same documented evaluation protocol. Random controls, ensembles and intermediate checkpoints are excluded.

In the native panel, LOO tracks five-shot (ρ = +.86, n = 25) and retrieval (+.73, n = 25), and retrieval tracks ARI (+.88, n = 25). The same relationships hold in the fixed-readout ResNet-9 panel (+.84, +.82 and +.97, each n = 13). DTD and CIFAR-100 agree more across native readouts (+.89, n = 22) than within ResNet-9 max2 (+.48, n = 9). LOO and mid geometric PCK give +.43 (n = 13) across native readouts and −.22 (n = 9) within ResNet-9 max2. The catalog gives context for which metrics are redundant and where tasks capture different properties.

## Matching and scoring

| Reported submission | Cached encoder and readout | Leaderboard |
| --- | --- | ---: |
| Original R9 | Original retry, seed 42, epoch 200, max2 | 62.60% |
| Tuned R9 | Selected LR/SIGReg continuation, seed 42, epoch 200, max2 | 61.37% |
| R9/400 | Independent 400-epoch schedule, seed 43, max2 | 62.53% |
| Jitter R9 | Strong-jitter continuation, seed 42, epoch 200, max2 | 60.63% |
| R18/400 | Independent 400-epoch schedule, seed 42, avgmaxstd | 64.73% |
| R18/800 | Seed 42, epoch 800 of the 1,600-epoch schedule, retained last_two_avgmax candidate | 65.63% |

All six local-candidate associations are provisional because the available leaderboard records do not bind an entry to ONNX bytes. The R18/800 submitted pooling is unresolved. Its retained multiscale candidate supplies local LOO, five-fold and macro only, so its removal affects those three correlations. Three local candidate checkpoints had different file hashes from the frozen evaluation references and matched their model tensors, epoch and optimizer step exactly. Dense Pet and correspondence attach to the encoder checkpoint and spatial layer. Pooled scores use the named readout. Common-input SADL diagnostics report their native readout separately. SADL covariance rank and pooled effective rank use distinct spectra and inputs. [Export audit](../LEADERBOARD_AUDIT.md) · [Local checkpoint crosswalk](data/checkpoint_crosswalk.csv) · [Submission matches](data/submission_matches.csv)

The aggregate gives each family one-sixth of the weight. Members share their family's weight equally. Each metric is scaled to [0, 1] using its observed minimum and maximum across the five complete matches. A constant metric would receive 0.5. Families, bounds, direction and weights use downstream values and coverage alone. Bounds stay fixed when observations are omitted. A submission needs every component to receive a score.

| Family | Members |
| --- | --- |
| Limited-label classification | Mean accuracy across both sides of 12 fixed 15/15 class partitions, 5-shot accuracy |
| Semantic organization | 5-NN, retrieval mAP, ARI, NMI |
| External classification | DTD and CIFAR-100 test accuracy |
| Dense segmentation | Final Pet mIoU |
| Correspondence | Final PCK@8px for geometry, photometric change, and translation with photometric change. Geometry averages translation, rotation, flip and crop-resize |
| Synthetic reasoning | CLEVR-light counting and distance test accuracy |

The primary score uses final spatial maps for proximity to the exported representation. The layer sensitivity gives equal weight to mid and final measurements within both spatial families. The score averages the normalized family values. The radar's shaded area illustrates the profile.

## Implications

Keep complementary tasks as diagnostics and prioritize mid-layer geometry and segmentation for a prospective check. A fixed suite across independently trained seeds, with pinned submission exports and an untouched comparison set, would test whether those candidates add repeatable information to the local probe. These six related submissions, repeated development-set use, incomplete coverage, architecture and recipe differences, and numerous correlated comparisons limit what can be inferred about predictive utility.

## Assets and reproduction

| Figure | PNG | SVG |
| --- | --- | --- |
| Metric correlations with counts and omission ranges | [PNG](figures/leaderboard_correlations.png) | [SVG](figures/leaderboard_correlations.svg) |
| Local and downstream scatterplots | [PNG](figures/leaderboard_scatterplots.png) | [SVG](figures/leaderboard_scatterplots.svg) |
| Normalized model profiles | [PNG](figures/downstream_radar.png) | [SVG](figures/downstream_radar.svg) |
| Catalog metric correlations | [PNG](figures/catalog_heatmap.png) | [SVG](figures/catalog_heatmap.svg) |

- [Matched values, missing flags and sources](data/matched_metrics.csv), [metric definitions](data/metric_definitions.csv), [all coefficients and architecture panels](data/leaderboard_correlations.csv), [individual omissions](data/leave_one_out.csv)
- [Aggregate comparison](data/aggregate_comparison.csv), [component weights and scaling](data/aggregate_metrics.csv), [radar values](data/aggregate_profiles.csv)
- [Catalog inputs](data/catalog_inputs.csv), [cohorts](data/catalog_cohorts.csv), [pairwise correlations](data/catalog_correlations.csv)

Run from the repository root with the existing environment. The analysis reads the catalog and cached reports, including the NBU archive. The optional --verify-checkpoints flag regenerates the local crosswalk without inference. Plotting reads the exported CSVs. All reported evaluation measurements came from caches.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python -B presentation-results/representation-leaderboard/analyze.py
    .venv/bin/python -B presentation-results/representation-leaderboard/plot.py
