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


def load_handoff(spec):
    """Load the tensor-only EMA extract and bind it to the documented Oscar run."""
    from experiments.lejepa.model import make_encoder

    saved = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
    readouts = {"gap": "average", "avgmax": "average-max"}
    if (saved["source_branch"] != "backbone.teacher"
            or str(saved["job_id"]) != str(spec["oscar_job"])
            or saved["width"] != spec["stage_widths"][0]
            or saved["readout"] != readouts[spec["readout"]]):
        raise ValueError("DINO handoff run, EMA branch, width, or readout differs from registry")
    model = make_encoder(spec)
    model.load_state_dict(saved["encoder_state_dict"], strict=True)
    return model


def random_backbone(spec):
    """Initialize the width-matched compact CNN configured in the registry."""
    from experiments.lejepa.model import make_encoder

    return make_encoder(spec)
