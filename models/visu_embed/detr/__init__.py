# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Visual features from a pretrained DETR encoder."""

from torch import nn

from .backbone import Joiner
from .transformer import Transformer


class DETR(nn.Module):
    def __init__(self, depth, dim, heads, weights=None):
        super().__init__()
        backbone = Joiner(dim)
        self.transformer = Transformer(depth, dim, heads)
        self.backbone = backbone
        self.input_proj = nn.Conv2d(2048, dim, 1)
        if weights is not None:
            self._load_encoder(weights)

    def _load_encoder(self, path):
        from utils.checkpoint import read_state_dict

        # DETR checkpoints also contain a decoder and task-specific heads.
        state = read_state_dict(path)
        expected = self.state_dict()
        self.load_state_dict({key: state[key] for key in expected if key in state}, strict=True)

    def forward(self, images):
        src, padding, pos = self.backbone(images)
        visual = self.input_proj(src).flatten(2).permute(2, 0, 1)
        return visual, padding.flatten(1), pos.flatten(2).permute(2, 0, 1)

    def encode_layer(self, index, visual, padding, pos):
        return self.transformer(index, visual, padding, pos)
