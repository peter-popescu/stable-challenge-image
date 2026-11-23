# Class-conditional representation energy

The two-full-resolution-view ResNet-9 retains a smaller fraction of the tuned control's between-class energy than its within-class energy in all three challenge domains. The strongest relative change is on Imagenette. The no-photometric CNN has a different failure pattern. Its between-class energy falls and its within-class energy grows in all three domains. With reconstruction, the two terms contract by similar proportions, and its between-to-within ratio remains close to the tuned control's.

## Two full-resolution views versus tuned ResNet-9

Both sets of cached embeddings use the native max2 readout with 1,024 dimensions. Each row uses the same development images in both checkpoints and recomputes the mean and class centroids within the indicated domain.

| Domain | Images | Between energy, tuned → two-view | Within energy, tuned → two-view | Between / within, tuned → two-view | Five-fold accuracy change |
|---|---:|---:|---:|---:|---:|
| All | 750 | 1,123.14 → 585.70 (−47.9%) | 708.83 → 530.33 (−25.2%) | 1.584 → 1.104 | −13.60 pp |
| Imagenette | 259 | 384.93 → 161.21 (−58.1%) | 948.61 → 782.24 (−17.5%) | .406 → .206 | −18.92 pp |
| Galaxy10 | 248 | 237.19 → 98.46 (−58.5%) | 662.25 → 369.40 (−44.2%) | .358 → .267 | −10.08 pp |
| EuroSAT | 243 | 534.85 → 380.02 (−28.9%) | 500.79 → 426.08 (−14.9%) | 1.068 → .892 | −11.52 pp |

The pooled between-class share of centered energy drops from 61.3% to 52.5%. Domain centroid separation accounts for 738.49 of the tuned model's pooled between-class energy and 374.34 of the two-view model's. The within-domain results establish that the reduction extends to class separation inside each domain. The training comparison also changes crop geometry, sample batch size, and optimizer update count.

The no-photometric model's pooled between-class energy falls 19.5% while its within-class energy grows 49.9%. EuroSAT shows the largest increase in within-class energy, 116.9%. The reconstruction model's pooled between and within energies fall 48.7% and 44.8%, respectively. On Galaxy10 the reconstruction model retains slightly more between than within variation, and on Imagenette both terms fall by about 47%. Its higher centered *fraction* in the earlier SADL report measured centered energy relative to the model's own total uncentered energy, so a larger fraction can coexist with a lower absolute centered energy.

## Definition and coverage

For raw embeddings (z_i), let (ar z) be the mean within the selected domain or pooled set, and let (ar z_c) be the mean for class (c). The population-weighted decomposition is

[
B=sum_crac{n_c}{N}|ar z_c-ar z|^2,qquad
W=rac{1}{N}sum_i|z_i-ar z_{y_i}|^2,qquad
rac{1}{N}sum_i|z_i-ar z|^2=B+W.
]

The CSV reports absolute energies, (B/W), (B/(B+W)), and energies per stored embedding dimension. Uniform feature scaling leaves the ratios unchanged. Absolute changes are easiest to interpret on matched readouts, with no per-image normalization or standardization applied here. The 750-image development manifest contains 29 observed classes. Galaxy10 has nine observed classes because class 8 has no development rows. The decomposition uses image counts as weights and uses the same labels for every representation. Class means are estimated on these development images, so the ratio describes separation on the observed sample. Variation within a class can carry information useful for retrieval, texture or other tasks.

The tables cover 192 endpoint readouts across 36 runs and initializations, plus 51 native milestone caches from the primary augmentation, CNN, ViT and duration studies. They include random encoder controls. Uncached checkpoints and older sweep cells outside those banks were outside this run. Existing fold predictions were joined by row, class, and fold, with feature hashes checked for readout-specific prediction caches. Domain accuracy uses the corresponding subset of the original five-fold predictions.

## Associations with downstream performance

On the same eight ResNet-9 endpoints, the between-to-within ratio ranks classification performance more closely than centered effective rank or SADL excitation. The association is also positive for classification within each domain. When architectures are pooled, the overall association is weaker and SADL excitation tracks classification and retrieval more closely.

| Matched endpoints | Downstream measure | Between / within ρ | Normalized rank ρ | Excitation ρ |
|---|---|---:|---:|---:|
| ResNet-9, 8 | Challenge five-fold | .98 | −.40 | .14 |
| ResNet-9, 8 | Challenge retrieval mAP | .76 | −.12 | .67 |
| Pooled architectures, 15 | Challenge five-fold | .19 | .16 | .44 |
| Pooled architectures, 15 | Challenge retrieval mAP | .19 | .20 | .57 |

Within ResNet-9 the domain-specific classification correlations for the energy ratio are 1.00 on Imagenette, .86 on Galaxy10 and .89 on EuroSAT. The comparison uses one native readout per run. The matched SADL rank and excitation were measured earlier on fixed challenge image batches, while the labelled energy terms use the development images. All coefficients are descriptive. The ratio and downstream metrics reuse development labels, and the experiments share recipe and seed choices. They provide no independent estimate of predictive accuracy on unseen data.

[Full energy table](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/class-energy/class-energy.csv) · [Matched CNN contrasts](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/class-energy/matched-comparisons.csv) · [Two-view energy retention plot](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/class-energy/two-view-energy-retention.png) · [Correlation table](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/class-energy/correlations.csv)

## Hierarchy from domain to image

Across 192 cached endpoint readouts and 51 native milestones, the three observed components sum to centered energy. The between-class-within-domain term is the image-count-weighted average of the three domain-level between-class terms. The between-domain term is the remaining pooled between-class energy. The between-image-within-class term is the within-class scatter on the single cached embedding for each development image.

| Encoder checkpoint | Between domains | Between classes within domains | Between images within classes | Single-view centered total |
|---|---:|---:|---:|---:|
| Tuned ResNet-9 | 738.49 | 384.65 | 708.83 | 1,831.97 |
| Two full-resolution views | 374.34 | 211.36 | 530.33 | 1,116.03 |
| No photometric augmentation | 628.61 | 275.80 | 1,062.38 | 1,966.79 |
| Masked reconstruction | 370.67 | 205.80 | 391.09 | 967.56 |

The two-view checkpoint loses 49.3% of between-domain energy, 45.1% of between-class energy within domains, and 25.2% of between-image energy within classes. The loss of class separation persists after accounting for domain centroids.

The development caches store one unaugmented feature vector per image. The SADL replay saved statistics of image-mean vectors, and the individual augmented vectors were discarded after each batch. The fourth term is therefore blank in the hierarchy table. For a full four-term decomposition, the first three terms would use image means formed from the same paired views used in the fourth term.

The earlier controlled-invariance caches retain one base vector and its distances to individual deterministic perturbations for three augmentation-study arms. These distances recover a two-view within-image term for each base/transform pair as the mean of squared distances divided by four. For example, at epoch 200 the jitter-pair energy is 37.73 for the tuned control and 10.19 for the strong-jitter checkpoint. These are separate controlled pairs over 128 sampled images. They do not cover the two-full-resolution-view checkpoint or provide the augmented vectors needed to compute the other three components on the same pairs.

[Hierarchical energy table](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/class-energy/hierarchical-energy.csv) · [Controlled pair energies](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/class-energy/controlled-view-pairs.csv)
