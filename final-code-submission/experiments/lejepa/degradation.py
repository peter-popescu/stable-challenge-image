"""Single-operation image degradations shared by training and evaluation."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter
import torch


SEVERITIES = {
    'resize': (0.35, 0.75),
    'blur': (0.5, 1.5),
    'noise': (0.02, 0.08),
    'jpeg': (25, 65),
}


def degrade(image, kind, severity, generator=None):
    if kind == 'resize':
        width, height = image.size
        small = (max(1, round(width * severity)), max(1, round(height * severity)))
        return image.resize(small, Image.Resampling.BOX).resize(image.size, Image.Resampling.BILINEAR)
    if kind == 'blur':
        return image.filter(ImageFilter.GaussianBlur(radius=severity))
    if kind == 'noise':
        pixels = np.asarray(image, dtype=np.float32)
        noise = torch.randn(pixels.shape, generator=generator).numpy()
        return Image.fromarray(np.rint(pixels + noise * (255 * severity)).clip(0, 255).astype(np.uint8))
    if kind == 'jpeg':
        with BytesIO() as buffer:
            image.save(buffer, format='JPEG', quality=int(severity), subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                return decoded.convert('RGB')
    raise ValueError(f'Unknown degradation: {kind}')


class RandomDegradation:
    def __init__(self, probability):
        self.probability = probability

    def __call__(self, image):
        if torch.rand(()).item() >= self.probability:
            return image
        kind = tuple(SEVERITIES)[torch.randint(len(SEVERITIES), ()).item()]
        low, high = SEVERITIES[kind]
        severity = (torch.randint(low, high + 1, ()).item() if kind == 'jpeg'
                    else torch.empty(()).uniform_(low, high).item())
        return degrade(image, kind, severity)
