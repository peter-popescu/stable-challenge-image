"""Export the last-two-stage mean/max R18 with raw horizontal-flip averaging."""
import argparse
from pathlib import Path

from torch import nn
import torch

from experiments.lejepa.export import export_encoder
from experiments.lejepa.model import load_encoder
from experiments.lejepa.next_round.frozen_readouts import MultiReadout
from experiments.lejepa.reproduction import digest


class Submission(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoders = nn.ModuleList([MultiReadout(encoder, 'resnet18', 'last_two_avgmax')])

    def forward(self, images):
        views = torch.cat([images, images.flip(-1)], dim=0)
        vectors = self.encoders[0](views)
        return vectors.unflatten(0, (2, -1)).mean(0)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Choose a new ONNX output path. File already exists: {args.output}')
    torch.set_num_threads(1)
    encoder = load_encoder(args.checkpoint)
    if encoder.experiment_config.get('backbone') != 'resnet18':
        parser.error('Expected a compact ResNet-18 checkpoint')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_encoder(Submission(encoder), args.output, exact_width=True)
    print(f'Encoder parameters: {sum(p.numel() for p in encoder.parameters()):,}')
    print(f'{args.output.stat().st_size} bytes, SHA-256 {digest(args.output)}')


if __name__ == '__main__':
    main()
