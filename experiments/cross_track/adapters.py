"""Frozen encoders. All entry points accept normalized NCHW RGB tensors."""
import os
from pathlib import Path

import numpy as np
import torch

from experiments.lejepa.downstream.common import load, spatial
from experiments.lejepa.sweep import digest


def artifact(path):
    return Path(os.path.expandvars(path))


def verified(path, expected):
    path = artifact(path)
    actual = digest(path)
    if expected and actual != expected:
        raise ValueError(f"Digest mismatch: {path} ({actual})")
    return path, actual


def random_vit(spec):
    from experiments.lejepa.vit_locale.vit import TinyViT

    return TinyViT()


class Encoder:
    """Expose the delivered graph, native PyTorch readout and pre-readout maps."""

    def __init__(self, row, device, *, enable_export=True):
        self.row = row
        self.spec = row.get("spec")
        self.identities = {}
        self.model = None
        self.session = None
        self.export_parity_verified = False
        if self.spec:
            self.spec = dict(self.spec)
            if "checkpoint" in self.spec:
                path, sha = verified(self.spec["checkpoint"], row.get("checkpoint_sha256"))
                self.spec["checkpoint"] = str(path)
                self.identities["checkpoint_sha256"] = sha
            self.model = load(self.spec, device)
        self.device = device
        if row.get("onnx") and enable_export:
            import onnxruntime as ort

            path, sha = verified(row["onnx"], row.get("onnx_sha256"))
            options = ort.SessionOptions()
            options.intra_op_num_threads = min(4, int(os.environ.get("OMP_NUM_THREADS", "2")))
            options.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            self.session = ort.InferenceSession(str(path), options, providers=providers)
            self.identities["onnx_sha256"] = sha

    def onnx(self, x):
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or x.shape[1:] != (3, 96, 96):
            raise ValueError("Expected a single 96-pixel RGB input")
        z, = self.session.run(None, {inputs[0].name: x.cpu().numpy()})
        dim = self.row["native_dim"]
        if z.shape != (len(x), 1024) or not np.isfinite(z).all():
            raise ValueError("Invalid challenge ONNX embeddings")
        if np.any(z[:, dim:] != 0):
            raise ValueError(f"Unexpected nonzero channels beyond native width {dim}")
        return z[:, :dim]

    @torch.inference_mode()
    def maps(self, x):
        return spatial(self.model, x.to(self.device), self.spec)

    @torch.inference_mode()
    def single(self, x):
        return self._single(x.to(self.device))

    def _single(self, x):
        kind = self.row["readout"]
        if self.spec["backbone"] == "vit-tiny-p8":
            return self.model.pooled(x, (kind,))[kind]
        if kind == "last_two_avgmax":
            from experiments.lejepa.next_round.frozen_readouts import readout_arrays, stage_maps

            return readout_arrays(stage_maps(self.model, x, self.spec["backbone"]),
                                  self.spec["backbone"])[kind]
        if kind == "custom":
            return self.model(x)
        from experiments.lejepa.readouts import SpatialReadout

        return SpatialReadout(kind)(self.maps(x)["final"])

    @torch.inference_mode()
    def embed(self, x, settings):
        values = {}
        if "native" in settings:
            verified_torch = self.row.get("native_execution") == "verified_torch" and self.export_parity_verified
            values["native"] = (self.onnx(x) if self.session and not verified_torch
                                else self.single(x).cpu().numpy())
        if "single" in settings:
            values["single"] = self.single(x).cpu().numpy()
        if "common" in settings:
            values["common"] = self.maps(x)["final"].mean((-2, -1)).cpu().numpy()
        return values

    @torch.inference_mode()
    def smoke(self, images):
        details = dict(self.identities)
        if self.model is not None:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):
                raise ValueError("Encoder is not frozen")
            details["backbone_parameters"] = sum(p.numel() for p in self.model.parameters())
            details["map_shapes"] = {k: list(v.shape[1:]) for k, v in self.maps(images).items()}
            for value in self.maps(images).values():
                if value.ndim != 4 or not torch.isfinite(value).all():
                    raise ValueError("Invalid spatial features")
            single = self.single(images)
            if single.shape != (len(images), self.row["native_dim"]) or not torch.isfinite(single).all():
                raise ValueError("Invalid single-view embedding")
        if self.session:
            details["onnx_providers"] = self.session.get_providers()
            actual = self.onnx(images)
            if self.model is not None:
                recipe = self.row.get("tta")
                expected = single
                if recipe == "raw flip mean":
                    expected = (expected + self.single(images.flip(-1))) * 0.5
                elif recipe == "original and 2 center zooms with flips":
                    from .swav import zoom_flip

                    expected = zoom_flip(self.single, images)
                elif recipe != "none":
                    raise ValueError(f"Unknown parity recipe: {recipe}")
                expected = expected.cpu().numpy()
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
                details["onnx_parity_max_abs"] = float(np.max(np.abs(actual - expected)))
                self.export_parity_verified = True
        return details
