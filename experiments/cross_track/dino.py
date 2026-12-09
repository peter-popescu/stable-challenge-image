"""Strict encoder-only loader for Chris's compatible DINO EMA checkpoints."""
import torch


def load_ema(spec):
    from experiments.lejepa.model import make_encoder

    backbone = spec["backbone"]
    if backbone not in ("resnet18", "vit-tiny-p8"):
        raise ValueError(f"Unverified DINO encoder architecture: {backbone}")
    encoder = make_encoder(spec)
    # Lightning checkpoints are pickle containers. Use this loader only for
    # author-supplied artifacts with a verified digest.
    checkpoint = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
    prefix = spec.get("prefix", "backbone.teacher.")
    state_dict = checkpoint[spec.get("state_key", "state_dict")]
    teacher = {key.removeprefix(prefix): value for key, value in state_dict.items()
               if key.startswith(prefix)}
    encoder.load_state_dict(teacher, strict=True)
    return encoder
