# SADL on challenge-image LeJEPA

## Checkpoint findings

Job **216645** produced 15 successful replays before a legacy MAE configuration stopped the inventory. The approved CPU recovery job **216661** completed the remaining checkpoints and preflight. The combined results cover 65 checkpoints and initializations. The legacy crop-and-flip MAE uses one full-resolution unmasked input for its native diagnostic, with no jitter or grayscale. The table reports three-batch means. The encoder columns use common 256-image inference batches. The capacity and projected columns use each recipe's training-mode replay with cloned BN buffers. ResNet-9 with two views uses 256 images per native batch. The other CNNs use 128. [Consolidated metrics](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/metrics.csv) · [Normalized spectra](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/normalized-spectra.png) · [Demand versus supply](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/demand-vs-supply.png)

| Checkpoint | Common encoder rank / ceiling | Common centered fraction | Native encoder / projector rank | Demand | Supply | Gap | SIGReg | Active | Challenge five-fold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned ResNet-9, moderate jitter | 24.98 / 255 | 24.7% | 20.65 / 39.77 | .686 | .350 | .336 | 6.111 | 3/3 | 73.07% |
| No-photometric ResNet-9 | 24.50 / 255 | 26.3% | 20.15 / 56.64 | .790 | .333 | .457 | 4.346 | 3/3 | 52.27% |
| Strong-jitter ResNet-9 | 26.97 / 255 | 24.7% | 20.37 / 36.13 | .657 | .356 | .302 | 6.732 | 3/3 | 72.80% |
| Two full-resolution views | 30.18 / 255 | 16.1% | 30.86 / 38.54 | .533 | .236 | .297 | 5.600 | 3/3 | 59.47% |
| Statistical-pooling ResNet-9 | 17.06 / 255 | 18.4% | 15.87 / 43.36 | .709 | .254 | .455 | 5.863 | 3/3 | 73.20% |
| Reconstruction ResNet-9 | 27.81 / 255 | 31.0% | 21.98 / 39.73 | .685 | .401 | .284 | 6.031 | 3/3 | 70.67% |
| Compact ResNet-18, independent 200 | 18.88 / 255 | 68.2% | 20.18 / 39.52 | .682 | .377 | .305 | 6.079 | 3/3 | 72.93% |
| Compact ResNet-18, independent 400 | 25.29 / 255 | 73.9% | 24.90 / 50.79 | .751 | .446 | .305 | 4.965 | 3/3 | 74.40% |
| Compact ResNet-18, 1600-epoch schedule at 593 | 34.19 / 255 | 77.8% | 32.45 / 61.27 | .798 | .522 | .276 | 4.488 | 3/3 | — |

- **No photometric augmentation.** The encoder has about the same centered rank and slightly more centered energy than the tuned control, despite a roughly 21-point classification deficit. Native batch-statistics replay shows a broader projector and lower SIGReg, with modestly lower encoder excitation (.333 versus .350). The larger gap is mainly a higher demand signal. This supports a projected-versus-encoder mismatch, but gives little evidence of additional low-dimensional encoder collapse relative to the control. Native retrieval mAP falls from .455 to .249, DTD from 39.4% to 21.8%, and final Pet mIoU from 51.0% to 44.6%.
- **Two full-resolution views.** Common-input centered energy falls 39.7%, while effective rank rises from 24.98 to 30.18. The remaining sample variation occupies more modes but has less total energy. Native supply is the lowest in the CNN table and endpoint demand is also lower.
- **Masked reconstruction.** The centered energy fraction rises 6.3 percentage points over tuned ResNet-9 and centered rank rises from 24.98 to 27.81. With the common protocol, excitation rises from .286 to .332. Native supply increases with similar demand, reducing the gap from .336 to .284. Final Pet mIoU rises to 52.0% while classification falls about 2.4 points. This supports better excitation without a uniform downstream gain.
- **Statistical pooling.** This encoder has lower rank and centered energy than the tuned control with similar challenge accuracy and higher DTD and Pet scores. Its pooled geometry and downstream utility can move in different directions. The paper's 5% centered-energy collapse threshold comes from control tasks, and even the lowest CNN in this table is well above it. [Paper, Section 4](https://arxiv.org/html/2611.21596v1#S4)
- **Compact ViT.** SIGReg has higher common rank than LocaLeReg (24.05 versus 15.75), higher centered energy (48.8% versus 30.7%), and a small classification and retrieval lead. LocaLeReg has higher DTD accuracy (24.5% versus 23.3%). SIGReg is a counterfactual diagnostic for LocaLeReg.
- **Patrick's ViT.** At 400 epochs the hybrid has higher encoder rank (31.12 versus 29.94), centered energy fraction (48.8% versus 42.1%), and excitation (.297 versus .267) than standalone LeJEPA. At 1600 the hybrid has lower rank (48.76 versus 51.53), but higher centered fraction (58.9% versus 38.6%) and excitation (.414 versus .348). Native challenge, retrieval, DTD and Pet scores favor the hybrid at both budgets. The handoff includes encoder weights only.
- **Long ResNet-18.** The fixed common-input replays on the same 1600-epoch schedule show rank rising from 21.52 at epoch 200 to 29.71 at 400 and 33.47 at 600. Over the same checkpoints, centered fractions are 71.8%, 76.6%, and 77.5%, and excitation is .267, .333, and .361. Five-fold accuracy is 74.13%, 75.60%, and 74.93%. The geometry kept improving through 600 as challenge accuracy dipped after 400. The separate 200- and 400-epoch runs use distinct LR schedules. [Fixed-batch learning curves](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/learning-curves.png) · [Logged training curves](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/logged-training-curves.png)

### Two-view encoder energy decomposition

Centered energy is the mean squared distance of an image embedding from its batch mean. Shared energy is the squared L2 norm of that batch mean. Their sum is the mean squared embedding norm. All values are means across three fixed batches. Each ratio is formed per batch and then averaged. These checkpoints both have 1,024 encoder dimensions and the table uses raw squared embedding units.

| Inputs and encoder mode | Checkpoint | Centered energy | Squared mean norm | Centered / shared | Centered / total |
|---|---|---:|---:|---:|---:|
| Common inputs, inference | Tuned ResNet-9 | 1,853.65 | 5,644.63 | .3285 | 24.73% |
| Common inputs, inference | Two full-resolution views | 1,117.71 | 5,831.78 | .1917 | 16.08% |
| Native views, inference | Tuned ResNet-9 | 1,237.68 | 4,168.37 | .2971 | 22.90% |
| Native views, inference | Two full-resolution views | 927.82 | 5,408.43 | .1716 | 14.65% |
| Native views, training-mode replay | Tuned ResNet-9 | 1,190.51 | 3,950.46 | .3015 | 23.16% |
| Native views, training-mode replay | Two full-resolution views | 927.35 | 5,411.74 | .1714 | 14.63% |

Under the common protocol the two-view checkpoint loses 735.94 units of centered energy (−39.7%) and gains 187.15 units of shared energy (+3.3%). Most of the change is in sample variation. The shared mean grows more under the native training-mode replay, where centered energy drops 22.1% and shared energy rises 37.0%. That replay also changes the augmentation and batch size. The common protocol gives the matched-input comparison. For existing files squared mean norm is recovered from total minus centered energy. Future replays also store the squared mean norm directly. [Energy columns in the consolidated metrics](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/metrics.csv)

### Variation between and within classes

A separate development-set analysis decomposes centered energy by label. On the cached two-view max2 embeddings, between-class energy falls 47.9% and within-class energy falls 25.2% versus the tuned control. The between-class component contracts disproportionately within each challenge domain as well. [Class-conditional energy report](CLASS_ENERGY.md)

### Exploratory downstream correlations

Using one common-input replay and one native downstream readout per eligible recipe, the 15 endpoints give Spearman ρ for excitation of .44 (classification), .57 (retrieval), .58 (DTD), and .60 (final Pet mIoU). Within eight ResNet-9 endpoints these are .14, .67, .26, and .14. Within ResNet-9, normalized rank correlates −.40 with classification and −.12 with retrieval. The pooled association is sensitive to architecture and readout. The four mean-pooled ViTs have positive correlations (.80 to 1), with recipe differences and a small sample. The two CLS ViT endpoints do not support a within-readout estimate. These comparisons reuse seeds and datasets and use four dependent outcomes per run. [Correlation table](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/correlations.csv)

## Method and upstream pin

Let \(\bar U\) be the sample-centered matrix, \(\Sigma_U=\bar U^\top\bar U/N\), and \(e_U=\max(\|U\|_F^2/(Nd_U),\epsilon)\). Excitation is

```text
F_exc(U) = logdet(I + γ Σ_U / e_U) / [m_U log(1 + γ d_U/m_U)]
m_U = min(N−1, d_U)
```

It responds to both the fraction of energy carried by sample variation and how that variation is distributed across eigenmodes. For transmission, form \(A_U=\Sigma_U+\rho\max[\operatorname{tr}(\Sigma_U)/d_U,\epsilon]I\) for each endpoint. Cholesky-whiten the cross-covariance on both sides to obtain \(K=L_H^{-1}\Sigma_{HZ}L_Z^{-\top}\). With \(m=\min(N-1,d_H,d_Z)\),

```text
k_exc = F_exc(H)
k_tr  = logdet(I + γ KᵀK) / [m log(1 + γ)]
k     = min(k_exc, k_tr)
q_reg = clip(1 − D(Z)/D(0), 0, 1)
q_exc = F_exc(stop_gradient(Z))
q     = sqrt((q_reg + ε)(q_exc + ε)), detached
SADL  = max(0, log(q + ε) − log(k + ε))²
```

The ideal unsmoothed demand is the geometric mean of the regularizer readout and endpoint excitation. The paper's Algorithm 1 places ε inside the interpolation and adds ε to demand and supply again in the log penalty. An exactly constant encoder can have a finite penalty and zero encoder gradient. The encoder-side ridge scale and uncentered energy retain their gradients. Transmission measures finite-ridge, second-order association. In particular, it can be high in a wide, small batch, where the two centered feature matrices can span almost the entire sample space. [Paper, Section 3 and Appendices A–B](https://arxiv.org/html/2611.21596v1#S3)

- Pinned public commit `d15b7b5d052ad7318d180206015c2275c3b6d098`. The released `CanonicalCapacityMatching` mode corresponding to the core method is `reference_excitation_free_energy` with `demand_alpha=.5`. Constructor defaults use `matching`, `demand_alpha=0`, and `bridge_weight=.09`. The public mode computes capacity from aligned flattened samples, uses width denominators, and smooths only the loss logs. It ships with the control runner. The pinned tree has no image trainer to inspect for an exact recipe replay. The preflight compares this public mode independently of the image adaptations. [Pinned implementation](https://github.com/zju3dv/SADL/blob/d15b7b5d052ad7318d180206015c2275c3b6d098/src/model/collapse_study/regularizers.py)
- Appendix H specifies mean-over-views excitation at both sites. In this port the projector runs on each individual view using the original training batch, and we pair means over the same per-image views for transmission too. SIGReg stays on the original concatenation of view embeddings. All existing views, including local crops, enter the mean with equal weight. Averaging mixed-resolution views and applying the image mean to transmission are explicit choices for our recipes. The paper's headline image Table 38 uses the original width denominators `d_U log(1+γ)` and `min(d_H,d_Z) log(1+γ)`. Table 49 separately reports finite-batch normalization. This port uses the rank-aware equations in Section 3 for training and main comparisons, and the consolidated CSV also includes headline-denominator sensitivity. [Image experiments](https://arxiv.org/html/2611.21596v1#A8) · [Finite-batch sensitivity](https://arxiv.org/html/2611.21596v1#A9.SS5)
- Initial settings are β=.01, α=.5, γ=9, ρ=.001 and ε=.000001. The weight is the paper's stated default, with β=.01 explicitly tabulated for control. Appendix H does not separately tabulate an image-specific weight. Capacity operations run in FP32 with autocast disabled. Existing whole-model precision is FP32 for the CNN and AMP FP16 for Patrick's ViT. SIGReg's exact shape-matched zero energy follows from its Epps–Pulley weights and the number of flattened samples. This avoids a second SIGReg forward, preserves the slice counter, and handles different batch sizes. The auxiliary loss adds no parameters or persistent buffers. [Numerical implementation and constants](https://arxiv.org/html/2611.21596v1#A2)

The strongest image gains in the paper appear early. ImageNet-LT and Galaxy10 use ViT-S/8 with VISReg, while CIFAR-10 and Imagenette use SIGReg. CIFAR-10 improves by 1.83 percentage points at epoch 1 and 0.026 points at epoch 100 with the headline normalization. Imagenette improves by 8.91 points at epoch 20 and .44 at epoch 800. The reported time-to-target comparison counts updates. Challenge gains and matched wall-clock speed remain empirical questions. [Image results](https://arxiv.org/html/2611.21596v1#A8) · [Time to target](https://arxiv.org/html/2611.21596v1#A9)

## Replay and analysis

The CPU run samples three disjoint 256-image challenge batches from the cached training parquet with seed 94621. Common inputs are single unaugmented 96×96 images with the challenge's normalization. Native inputs use the recorded augmentation recipe and the leading 128 or 256 images of each fixed batch, with per-batch deterministic seeds. The main encoder analysis uses inference-mode native embeddings. Projector replay compares saved BN statistics with per-batch BN on the same inference features. A separate native training-mode replay uses batch statistics at both sites for endpoint and rolling checkpoints with a projector. Cloned in-memory buffers preserve running statistics. SIGReg uses fixed independent slices per batch. LocaLeReg rows with a trained projector include SIGReg and SIGReg-calibrated demand as counterfactual diagnostics of projected geometry.

The raw files retain per-image norms, per-coordinate variance, centered singular values and population covariance eigenvalues, uncentered singular values, and both energy terms. The main effective rank uses Shannon entropy of trace-normalized covariance eigenvalues. Normalized rank divides by `min(images−1,width)`. The CSV also includes width-normalized rank and uncentered RankMe. Read the normalized rank with centered energy since trace normalization can give high rank to low-amplitude variation. Three batch means quantify replay sensitivity only. Patrick's handoff, random initializations, and encoder-only archives have no projected diagnostics. The live ResNet-18 rolling replay records a completed epoch, optimizer step and SHA-256. Its different training horizons have separate curves.

The correlation generator uses one endpoint and one preassigned native readout per run, with one mean of the three DTD splits. It keeps milestone trajectories out of the cross-section and restricts Patrick's cohort to the seed-0 400-epoch comparison. It reports Spearman coefficients and sample sizes without p-values. The common-input correlations are descriptive because related recipes, architectures and metrics share data and initialization. The CLS and patch-mean ViT analyses are available separately. A lower classification, retrieval, DTD or Pet score by itself is not evidence of collapse.

## Cost and launch gate

For N image means of widths `h,z` and `r=min(h,z)`, the feature-space transmission path is dominated by covariance and cross-covariance products, Cholesky whitening, triangular solves and a final Gram. Time is `O(N(h²+z²+hz)+h³+z³+hz(h+z)+r² max(h,z))`. The two excitation paths form Gram matrices on the smaller side via Sylvester's determinant identity. Matrix storage scales as `O(h²+z²+hz+r²+min(N,h)²+min(N,z)²)`, plus aligned representations, factor copies, autograd saves and solver workspace. The figures below count forward factorization and matrix products. They exclude backward, kernel launches, SIGReg and model activations.

| Recipe | Images × views | Encoder / projector width | Approx. forward GFLOPs | One copy of major FP32 matrices |
|---|---:|---:|---:|---:|
| Tuned ResNet-9 | 128 × 4 | 1024 / 512 | 2.31 | 8.13 MiB |
| Statistical pooling | 128 × 4 | 768 / 512 | 1.51 | 5.88 MiB |
| Compact ResNet-18 | 128 × 4 | 320 / 512 | .47 | 2.53 MiB |
| Two-view ResNet-9 | 256 × 2 | 1024 / 512 | 2.94 | 8.50 MiB |
| Patrick's ViT | 256 × 2 | 192 / 256 | .19 | 1.11 MiB |

CPU preflight in job **216661** passed. The maximum absolute error versus the pinned reference was 3.8×10⁻⁶ in the scalar metrics and 1.3×10⁻⁹ in the weighted encoder gradient. The finite-batch image variant agreed with the independent FP64 calculation to 4.8×10⁻⁶. CPU checks confirmed exact disabled-path CNN loss and gradient parity, no direct projector gradient from SADL, identical inference outputs and state keys, and finite gradients in the near-constant and rank-deficient fixtures. The near-constant fixture had a finite penalty and a zero gradient at the tested precision.

| Recipe | Added CPU embedding-step time | Added autograd saved storage |
|---|---:|---:|
| Tuned ResNet-9 | 57.6 ms | 15.88 MiB |
| Statistical pooling | 33.1 ms | 11.00 MiB |
| Compact ResNet-18 | 10.3 ms | 4.27 MiB |
| Two-view ResNet-9 | 63.0 ms | 18.00 MiB |
| Patrick's ViT | 5.2 ms | 2.14 MiB |

These eight-thread CPU medians compare SIGReg plus SADL against SIGReg alone in the embedding forward and backward. The memory numbers count additional unique storage retained by autograd. GPU AMP and end-to-end optimizer-step time and peak VRAM remain unmeasured. The GPU preflight can run synchronized paired optimizer steps on the two target recipes. [CPU preflight results](/nbu/people/ppopescu/stable-challenge-image-next-round/sadl/cpu-preflight.json)

The Hydra snapshot had one GPU request pending for resources, nine pending for priority, and nine blocked on dependencies. The running user jobs included the long ResNet-18 (**216364**) and ViT moderate (**216625**), and two further ViT training jobs were queued (**216627**, **216629**). Idle nodes included older cards. Hydra is a shared departmental research resource, its Slurm policy applies, and there was queue pressure for both general and modern-GPU requests. No GPU allocations or training were launched for SADL. The tuned ResNet-9 remains first once the diagnostics and exact-batch GPU preflight support a launch. Patrick's ViT is deferred. The no-jitter result does not support prioritizing a separate collapse-rescue run ahead of the tuned control. If a training run is launched, compare native readouts at retained milestones and at equal cumulative training wall time using the existing challenge, DTD, retrieval and dense suite. [Hydra policy](https://cs.brown.edu/about/system/services/hpc/) · [Hydra Slurm guide](https://cs.brown.edu/about/system/services/hpc/slurm/)

## Reproduction

The pinned source checksum is `bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e`. The independent preflight uses that file and a dense FP64 implementation of the paper equations. CNN training uses the tuned seed-42 200-epoch configuration, with a planned 200-epoch schedule from initialization. The historical control checkpoint path is recorded by the diagnostic inventory. The additive launchers preserve the hashes that ongoing jobs use for resume. The CNN accepts `sadl_weight` and the existing `--retain-every` option. The ViT adapter derives Patrick's pinned recipe and retains a projection snapshot beside each existing encoder milestone. No exports need to consume SADL state.

```bash
root=/nbu/people/ppopescu/stable-challenge-image-next-round/sadl
# Inside an appropriate Slurm allocation
bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.sadl.diagnose --output "$root/replay"
bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.sadl.preflight \
  --reference experiment_outputs/sadl-reference/regularizers.py \
  --device cuda --output "$root/gpu-preflight.json"
bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.sadl.report "$root"
# Full runs, gated on diagnostics, preflight and GPU availability
bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.sadl.train cnn \
  --config experiments/lejepa/sadl/resnet9-tuned-200.json --data data/train.parquet \
  --output "$root/resnet9-tuned-sadl" --retain-every 50
bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.sadl.train vit
```
