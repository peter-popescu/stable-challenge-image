# ViT LeJEPA augmentation transfer

The training baseline is Patrick's handed-off `lejepa-only/args.json` with SHA256 `41033490d758622e0ef60c2f1bd1d1024a97e53c76343a982b7e1e659e66d2b2`. The runner derives and writes each complete configuration to its NBU directory. It uses seed 0, 400 epochs, 20 epochs of per-step linear warmup to LR 0.001 and cosine to 0.00001, AdamW with betas (0.9, 0.95), selective weight decay 0.05, six persistent workers, and drop-last batches. The encoder has 4,514,112 parameters, width 192, patch size 8, ten blocks and three heads. The native training readout is the mean over final normalized patch tokens. The projector is 192 → 1024 → 1024 → 256 with the original BN and ReLU placement. CUDA forward uses FP16 autocast and GradScaler. The two loss terms run entirely in FP32 and SIGReg uses 1024 slices with weight 0.02.

| Arm | Jitter magnitudes | Jitter / grayscale p | Crop geometry | Batch | Training | Endpoint evaluation |
|---|---|---|---|---:|---:|---:|
| Patrick control | .4/.4/.2/.1 | .8/.2 | Two 96 px, area [.2, 1], aspect [.75, 4/3] | 256 | existing | existing |
| ViT moderate | .2/.2/.2/.02 | .5/.05 | Patrick geometry | 256 | 216625 | 216626 |
| ViT multicrop | .4/.4/.2/.1 | .8/.2 | Two 96 px at [.6, 1] plus two 48 px at [.3, .6], aspect [.9, 1.1] | 128 | 216627 | 216628 |
| ViT multicrop-moderate | .2/.2/.2/.02 | .5/.05 | Same multicrop geometry | 128 | 216629 | 216630 |

CNN photometric magnitudes and probabilities and CNN multicrop geometry are moved into Patrick's torchvision v2 uint8 crop pipeline. Bicubic antialiasing, transform order, horizontal flip p=.5, and ImageNet normalization remain common. The original fixed-resolution timm encoder is used for ViT moderate. Multicrop uses the existing dynamic ViT with the original fused-attention setting restored and a strict transfer of the initial state. The CPU and GPU preflights check the two implementations at 96 px. The model uses a temporary unused decoder at initialization to reproduce Patrick's original RNG draws before projector construction. It then discards the decoder before optimization. There is no reconstruction objective or decoder checkpoint.

The scheduler has the same epoch horizon and endpoints in all arms, with 580 or 1160 warmup steps depending on views. At batch 256, 29 updates per epoch expose 7,424 original images. Batch 128 gives 58 updates with the same image exposures and original dataset. Over 400 epochs these are 11,600 versus 23,200 attempted optimizer updates and 2,969,600 image exposures in either recipe. AMP overflow skips are logged separately. The original encoder sees 74,240 tokens per step, compared with 46,592 in multicrop including CLS. Across equal image exposure, multicrop sees about 25.5% more tokens and an estimated 23% more transformer-block forward MACs. The estimate uses attention and linear layers at sequence lengths 37 and 145 and excludes patch projection, projector, backward and overhead.

Both recipes flatten 512 vectors per SIGReg step. The control draws two full-resolution vectors for each of 256 images. Multicrop has four vectors for each of 128 images, half from 48 px crops. Both use the two-global center. Control residuals each have weight 1/2. Multicrop residuals each have weight 1/4 and the local crops do not contribute to the center. The logged training curves compare epochs, attempted steps and cumulative training time. Hardware, preprocessing and timing boundaries differ across the historical and new runs. Resume restores weights, optimizer, scaler, SIGReg step counter, LR history and generator state. Six persistent augmentation workers are reinitialized after a Slurm restart, so a resumed trajectory can differ from an uninterrupted run.

NBU outputs are in `/nbu/people/ppopescu/stable-challenge-image-next-round/vit-transfer`. Each training allocation is gated on an exact-batch real-image GPU preflight. CPU compatibility and short GPU preflight jobs are **216631** and **216632**. The training runner saves a rolling checkpoint and an encoder-only archive with fixed challenge probes at 50, 100, 200, 300 and 400. Final evaluations cover all prespecified readouts and the existing dense and external probes. Only native and the best development five-fold readout are exported. External test scores do not enter selection. Report job **216633** aggregates results after the three endpoint jobs terminate.

ResNet-18's live training is independent. Job **216623** evaluates the saved 200 and 400 archives at native GAP, final mean+max, final mean+max+std and three multiscale readouts. Job **216634** evaluates 600 and 800 after the current ResNet-18 allocation completes. A milestone's best development readout is exported if it reaches the historical threshold of 76.27% five-fold. All artifacts are written under the ViT transfer root, while ResNet-18 archive checkpoints are read in place.

```bash
root=/nbu/people/ppopescu/stable-challenge-image-next-round/vit-transfer
squeue -j 216625,216627,216629,216632 --start
sacct -j 216623,216625,216626,216627,216628,216629,216630,216631,216632,216633,216634 -X -o JobID,JobName,State,Elapsed,ExitCode
tail -F "$root/logs/vit-transfer-preflights-216632.log"
```
