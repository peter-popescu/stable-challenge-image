"""Compact timm ViT with native CLS and spatial patch readouts."""
from functools import lru_cache

import torch
from torch.nn import functional as F
from timm.models.vision_transformer import VisionTransformer

from ..readouts import SpatialReadout


@lru_cache(maxsize=8)
def position_resize(height, width):
    # Interpolate the basis on CPU and apply the resulting linear map on GPU.
    # CUDA bicubic interpolation backward cannot run in deterministic mode.
    basis = torch.eye(144).reshape(144, 1, 12, 12)
    return F.interpolate(basis, size=(height, width), mode='bicubic',
                         align_corners=False, antialias=True).flatten(1).T.contiguous()


class TinyViT(VisionTransformer):
    def __init__(self):
        super().__init__(img_size=96, patch_size=8, embed_dim=192, depth=10,
                         num_heads=3, mlp_ratio=4, num_classes=0, global_pool='token',
                         dynamic_img_size=True)
        # Use the same explicit attention implementation in training and ONNX.
        for block in self.blocks:
            block.attn.fused_attn = False

    def _pos_embed(self, x):
        height, width = x.shape[1:3]
        if (height, width) == (12, 12):
            position = self.pos_embed
        else:
            matrix = position_resize(height, width).to(self.pos_embed)
            position = torch.cat([self.pos_embed[:, :1], matrix @ self.pos_embed[:, 1:]], 1)
        tokens = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x.flatten(1, 2)], 1)
        return self.pos_drop(tokens + position)

    def tokens(self, image, layers):
        height, width = image.shape[-2:]
        x = self.norm_pre(self._pos_embed(self.patch_embed(image)))
        outputs = {}
        for depth, block in enumerate(self.blocks, 1):
            x = block(x)
            if depth in layers:
                normalized = self.norm(x)
                grid = normalized[:, self.num_prefix_tokens:].transpose(1, 2)
                outputs[depth] = grid.reshape(image.shape[0], self.embed_dim, height // 8, width // 8)
        return self.norm(x)[:, 0], outputs

    def spatial(self, image):
        return self.tokens(image, (10,))[1][10]

    def pooled(self, image, kinds):
        layers = (3, 5, 8, 10) if 'block_means' in kinds else (10,)
        cls, maps = self.tokens(image, layers)
        final = maps[10]
        out = {}
        for kind in kinds:
            if kind == 'cls':
                out[kind] = cls
            elif kind == 'block_means':
                out[kind] = torch.cat([maps[i].mean((-2, -1)) for i in layers], 1)
            elif kind == 'cls_avgmaxstd':
                out[kind] = torch.cat([cls, SpatialReadout('avgmaxstd')(final)], 1)
            else:
                out[kind] = SpatialReadout(kind)(final)
        return out
