"""Export one trained run with different readouts, without retraining.

    uv run export_variants.py runs/hyb-w03-e1600                   # all variants
    uv run export_variants.py runs/hyb-w03-e1600 --variants mean-flip

Writes <run>/model_<variant>.onnx for each variant, all from the same weights (<run>/last.pt):

  mean          mean of the final-layer patch tokens (what mae_train.py exports as model.onnx)
  mean-flip     the same, averaged over the image and the image mirrored left-right
  meanmax       mean and max of the final-layer patch tokens, concatenated (2 x embed-dim features)
  meanmax-flip  the same, averaged over the image and its mirror image
  zoom-flip     mean, averaged over six views: the image and its centre crops of 80 and 64 px enlarged to
                96 px, each also mirrored left-right

The mirror-image average is Pascal's SwAV --flip-average (+2.7 leaderboard points with the same weights),
the centre crops his --zoom-average. Training flips half the views, so the encoder should give an image and
its mirror image the same embedding; averaging evens out where it does not quite. Each variant costs more
inference passes but has the same file size. Score them with challenge_score.py and shift_score.py.
"""

import argparse
import json
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from export_onnx import export_onnx
from mae_train import Encoder, build_mae

SIZE = 96
ZOOM_CROP_SIZES = (96, 80, 64)  # centre crops for zoom-flip: the image, the middle 69 % and 44 % of its area


class FlipAverage(nn.Module):
    """Mean of the encoder's outputs for an image and for the image mirrored left-right."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        return (self.encoder(x) + self.encoder(torch.flip(x, dims=[3]))) / 2


class ZoomFlipAverage(nn.Module):
    """Mean of the encoder's outputs over centre crops enlarged to full size, and their mirror images."""

    def __init__(self, encoder, crop_sizes=ZOOM_CROP_SIZES):
        super().__init__()
        self.encoder, self.crop_sizes = encoder, tuple(crop_sizes)

    def forward(self, x):
        out = []
        for size in self.crop_sizes:
            start = (SIZE - size) // 2
            view = x[:, :, start:start + size, start:start + size]
            if size != SIZE:
                view = F.interpolate(view, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            out += [self.encoder(view), self.encoder(torch.flip(view, dims=[3]))]
        return torch.stack(out).mean(0)


VARIANTS = {
    "mean": lambda vit: Encoder(vit, "mean"),
    "mean-flip": lambda vit: FlipAverage(Encoder(vit, "mean")),
    "meanmax": lambda vit: Encoder(vit, "mean+max"),
    "meanmax-flip": lambda vit: FlipAverage(Encoder(vit, "mean+max")),
    "zoom-flip": lambda vit: ZoomFlipAverage(Encoder(vit, "mean")),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run directory containing last.pt and args.json")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    a = p.parse_args()

    with open(os.path.join(a.run, "args.json")) as f:
        run_args = SimpleNamespace(**json.load(f))
    if getattr(run_args, "feature_layers", ""):
        raise SystemExit("export_variants.py reads the final layer; this run was trained with --feature-layers")
    mae, vit = build_mae(run_args)
    ck = torch.load(os.path.join(a.run, "last.pt"), map_location="cpu", weights_only=False)
    mae.load_state_dict(ck["model"])
    print(f"loaded {a.run}/last.pt (epoch {ck['epoch'] + 1})")

    for name in a.variants:
        path = os.path.join(a.run, f"model_{name}.onnx")
        export_onnx(VARIANTS[name](vit).eval(), path)
        print(f"  {name:13s} -> {path} ({os.path.getsize(path) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
