"""Export two frozen readouts using Patrick's existing model loader and pooling."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from experiments.lejepa.cnn_round.downstream import ExportReadout
from experiments.lejepa.cnn_round.handoff import load_encoder
from experiments.lejepa.export import export_encoder
from experiments.lejepa.sweep import digest


class FlipAverage(nn.Module):
    def __init__(self, single_view):
        super().__init__()
        self.single_view = single_view

    def forward(self, x):
        return (self.single_view(x) + self.single_view(x.flip((-1,)))) * 0.5


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('handoff', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    images = torch.randn((4, 3, 96, 96), generator=torch.Generator().manual_seed(42))
    identities = [
        ('hyb-w03-e1600', 'hyb1600', '9f7810853db05de32b2f8e8660c93a522e6f46c445f7f104ee52357622a42553'),
        ('fin-dl-s0', 'fin-dl', '438c89b692c5ecf159c1bcc23fdd4600c9ab3fefedf08c646970e751d39841e6'),
    ]
    for checkpoint, tag, expected_sha in identities:
        folder = args.handoff / checkpoint
        weights = folder / 'encoder.pt'
        if digest(weights) != expected_sha:
            raise ValueError(f'Unexpected checkpoint digest for {weights}')
        spec = {'checkpoint': str(weights), 'backbone': 'vit-tiny-p8'}
        model = load_encoder(spec)
        native = session(folder / 'model.onnx')
        base = ExportReadout(model, spec, 'gap')
        original = native.run(None, {'image': images.numpy()})[0]
        mirrored = native.run(None, {'image': images.flip((-1,)).numpy()})[0]
        with torch.inference_mode():
            np.testing.assert_allclose(base(images).numpy(), original[:, :192], atol=1e-5, rtol=0)
        flip = args.output / f'mae-{tag}-flip-raw.onnx'
        if not flip.exists():
            export_encoder(FlipAverage(base), flip, exact_width=True)
        actual = session(flip).run(None, {'image': images.numpy()})[0]
        np.testing.assert_allclose(actual, (original + mirrored) * 0.5, atol=1e-5, rtol=0)
        if tag == 'hyb1600':
            stats = args.output / 'mae-hyb1600-avgmaxstd.onnx'
            if not stats.exists():
                export_encoder(ExportReadout(model, spec, 'avgmaxstd'), stats, exact_width=True)
            actual = session(stats).run(None, {'image': images.numpy()})[0]
            np.testing.assert_allclose(actual[:, :192], original[:, :192], atol=1e-5, rtol=0)
            assert np.count_nonzero(actual[:, 576:]) == 0


if __name__ == '__main__':
    main()
