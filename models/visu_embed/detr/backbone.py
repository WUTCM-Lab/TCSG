# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""ResNet-50 feature grid and sine position encodings adapted from DETR."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import FrozenBatchNorm2d


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        model = resnet50(norm_layer=FrozenBatchNorm2d)
        for name, param in model.named_parameters():
            if not name.startswith(("layer2.", "layer3.", "layer4.")):
                param.requires_grad_(False)
        self.body = IntermediateLayerGetter(model, return_layers={"layer4": "0"})

    def forward(self, images):
        x = self.body(images.tensors)["0"]
        padding = F.interpolate(images.mask[None].float(), size=x.shape[-2:])[0].bool()
        return x, padding


class PositionEmbeddingSine(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.num_pos_feats = dim // 2

    def forward(self, padding):
        valid = ~padding
        y = valid.cumsum(1, dtype=torch.float32)
        x = valid.cumsum(2, dtype=torch.float32)
        y = y / (y[:, -1:, :] + 1e-6) * (2 * math.pi)
        x = x / (x[:, :, -1:] + 1e-6) * (2 * math.pi)

        index = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        periods = 10000 ** (2 * (index // 2) / self.num_pos_feats)
        x = x.unsqueeze(-1) / periods
        y = y.unsqueeze(-1) / periods
        x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=4).flatten(3)
        y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), dim=4).flatten(3)
        return torch.cat((y, x), dim=3).permute(0, 3, 1, 2)


class Joiner(nn.Sequential):
    def __init__(self, dim):
        super().__init__(Backbone(), PositionEmbeddingSine(dim))

    def forward(self, images):
        features, padding = self[0](images)
        return features, padding, self[1](padding).to(features.dtype)
