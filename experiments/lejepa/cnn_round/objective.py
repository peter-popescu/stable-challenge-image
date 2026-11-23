"""CNN-only objective extensions for the next LeJEPA round."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from stable_pretraining.methods.lejepa import LeJEPA, LeJEPAOutput


class GlobalOnlyLeJEPA(LeJEPA):
    def forward(self, global_views=None, local_views=None, images=None):
        if not self.training:
            return super().forward(images=images)
        features = self.backbone(torch.cat(global_views))
        projected = self.projector(features).reshape(len(global_views), len(global_views[0]), -1)
        loss, inv, sigreg = self._compute_loss(
            projected.float(), len(global_views), self.sigreg, self.lamb)
        return LeJEPAOutput(loss=loss, embedding=features.detach(), inv_loss=inv, sigreg_loss=sigreg)


class MaskedReconstruction(nn.Module):
    """A pixel head and masked-view BN buffers. Encoder parameters live in LeJEPA."""
    patch = 8
    ratio = 0.75
    bn_fields = ('running_mean', 'running_var', 'num_batches_tracked')

    def __init__(self, backbone):
        super().__init__()
        self.bn_names = [name for name, layer in backbone.named_modules()
                         if isinstance(layer, nn.BatchNorm2d)]
        for i, name in enumerate(self.bn_names):
            layer = backbone.get_submodule(name)
            for field in self.bn_fields:
                self.register_buffer(f'bn_{i}_{field}', getattr(layer, field).clone())
        # Initializing the auxiliary head must not advance the main CPU RNG.
        with torch.random.fork_rng(devices=[]):
            self.head = nn.Conv2d(backbone.spatial_channels, 3 * self.patch**2, 1)

    @contextmanager
    def masked_statistics(self, backbone):
        original = []
        try:
            for i, name in enumerate(self.bn_names):
                layer = backbone.get_submodule(name)
                for field in self.bn_fields:
                    original.append((layer, field, getattr(layer, field)))
                    setattr(layer, field, getattr(self, f'bn_{i}_{field}'))
            yield
        finally:
            for layer, field, value in original:
                setattr(layer, field, value)

    def mask(self, x):
        b, _, h, w = x.shape
        grid = h // self.patch, w // self.patch
        count = grid[0] * grid[1]
        picks = torch.rand(b, count, device=x.device).argsort(1)[:, :int(count*self.ratio)]
        return torch.zeros(b, count, device=x.device, dtype=torch.bool).scatter_(1, picks, True).reshape(b, *grid)

    def patchify(self, image):
        b, c, h, w = image.shape
        p = self.patch
        return image.reshape(b, c, h//p, p, w//p, p).permute(0, 2, 4, 1, 3, 5).flatten(3)

    def forward(self, backbone, global_views):
        x = torch.cat(global_views)
        mask = self.mask(x)
        pixels = mask.repeat_interleave(self.patch, 1).repeat_interleave(self.patch, 2)
        with self.masked_statistics(backbone):
            spatial = backbone.spatial(x.masked_fill(pixels[:, None], 0))
        pred = F.pixel_shuffle(self.head(spatial), self.patch)
        target = self.patchify(x.float())
        target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        error = (self.patchify(pred.float()) - target).square().mean(-1)
        return (error * mask).sum() / mask.sum()
