# LeJEPA slide

## Left side · method diagram text

**Two global views (96 × 96) + two local views (48 × 48)**  
→ **Shared encoder** → **Training-only projector** → projected views (z_1,ldots,z_4)

- **Alignment:** Average the two global projections **per image**. Pull all four projected views toward this center with MSE.
- **Collapse prevention:** Apply sliced Epps–Pulley SIGReg to the pooled set of projected view–image samples, encouraging normality along random projections.
- **Inference:** One 96 × 96 image → encoder + frozen readout. The selected compact ResNet-18 multiscale ONNX is **16.66 MiB** under the **20 MiB** limit.

The standard CNN implementation computes (c_b=(z_{1,b}+z_{2,b})/2), then
(L=\operatorname{mean}_{v,b,k}(z_{v,b,k}-c_{b,k})^2 + \lambda\,\mathrm{SIGReg}(\operatorname{reshape}(z,[VB,K]))).
The MSE averages equally over all views, examples and coordinates. The center stays in the gradient graph. The two global views form the center and also contribute to the MSE. The projector and regularizer are training-only. The tuned CNN recipe uses (lambda=0.005).

Implementation evidence is in [the local model constructor](../experiments/lejepa/model.py), [the installed SPT loss](../.venv/lib/python3.12/site-packages/stable_pretraining/methods/lejepa.py#L268), [the training data pipeline](../experiments/lejepa/data.py), and [the export code](../experiments/lejepa/export.py).

## Upper right · training progress

Use [training_epochs.png](figures/training_epochs.png). Curves connect checkpoints from a single training schedule. Diamonds show endpoints from separate shorter schedules. The R9 error bar is mean ± sample SD across three tuned seeds at 200 epochs.

## Lower right · matched ablations

Use the [local LOO table](SLIDE_TABLE.md), with the clean-trained corruption result beneath it. Keep the three-seed and recipe labels visible. The [five-fold version](SLIDE_TABLE_FIVEFOLD.md) is available if the group chooses that protocol for every method.

## Speaker notes · about 80 seconds

LeJEPA uses two global and two local crops. We align the projected views to the mean of the two global views and use SIGReg to keep the projections from collapsing. At inference we export the encoder and readout.

Tuning the learning rate and SIGReg weight added about three points across three matched seeds. Keeping photometric augmentation mattered much more than making it stronger. Removing it cost 21 points. Smaller crops and extra local views also hurt, and the two-full-resolution recipe lost 12 points while changing crop geometry and update count. LocaLeReg and masked reconstruction gave no native classification gain in these comparisons.

Readout changes helped expose features already in the backbone. On the same 400-epoch ResNet-18 weights, multiscale pooling lifted LOO from 74.3 to 76.1. The long ResNet-18 was already near its native plateau by 400 epochs. The multicrop ViT improved through 600 to 800 epochs, then gave back some of that gain.

Degradation training traded a small clean loss for a 24-point gain on fixed corruptions. Across the reported ResNet-9 submissions, leaderboard scores stayed between 60.6 and 62.6 percent as development improved. The two reported ResNet-18 submissions reached 64.7 and 65.6 percent. We still need the submitted ONNX files to verify those exact export matches.
