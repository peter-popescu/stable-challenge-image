"""Pascal's frozen SwAV ResNet9, including the trained linear readout."""
import torch
from torch import nn
from torch.nn import functional as F


def load_backbone(spec):
    from experiments.lejepa.model import Encoder

    model = Encoder("max2")
    model.fc = nn.Linear(1024, 1024)
    state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def zoom_flip(single, images):
    """The six-view recipe published on the degraded-views branch."""
    embeddings = []
    for size in (96, 80, 64):
        start = (96 - size) // 2
        crop = images[..., start:start + size, start:start + size]
        if size != 96:
            crop = F.interpolate(crop, scale_factor=96 / size, mode="bilinear", align_corners=False)
        embeddings.extend((single(crop), single(crop.flip(-1))))
    return torch.stack(embeddings).mean(0)
