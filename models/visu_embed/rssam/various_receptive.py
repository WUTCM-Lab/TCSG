"""Spatial gating in each stage of the RemoteSAM encoder."""

import math

from torch import nn


def _single_conv():
    branch = nn.Sequential()
    branch.add_module("conv", nn.Conv2d(1, 1, 1, bias=False))
    branch.add_module("bn", nn.BatchNorm2d(1))
    return branch


def _paired_conv():
    branch = nn.Sequential()
    branch.add_module("conv1", nn.Conv2d(1, 1, 1, bias=False))
    branch.add_module("bn1", nn.BatchNorm2d(1))
    branch.add_module("conv2", nn.Conv2d(1, 1, 3, padding=1, bias=False))
    branch.add_module("bn2", nn.BatchNorm2d(1))
    return branch


class RepBlock(nn.Module):
    """Two consecutive groups of 3x3, 1x1 and identity branches."""

    def __init__(self):
        super().__init__()
        self.activation = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.brb_3x3 = _paired_conv()
        self.brb_1x1 = _single_conv()
        self.brb_identity = nn.BatchNorm2d(1)
        self.brb_3x3_2 = _paired_conv()
        self.brb_1x1_2 = _single_conv()
        self.brb_identity_2 = nn.BatchNorm2d(1)

    def forward(self, x):
        first = self.activation(self.brb_1x1(x) + self.brb_3x3(x) + self.brb_identity(x))
        return self.sigmoid(
            self.brb_1x1_2(first) + self.brb_3x3_2(first) + self.brb_identity_2(first)
        )


class VariousReceptive(nn.Module):
    def __init__(self):
        super().__init__()
        self.repblock = RepBlock()

    def forward(self, x):
        batch, tokens, channels = x.shape
        size = math.isqrt(tokens)
        if size * size != tokens:
            raise ValueError("RemoteSAM expects a square feature grid.")
        spatial = x.view(batch, size, size, channels).permute(0, 3, 1, 2)
        weight = self.repblock(spatial.mean(dim=1, keepdim=True))
        return (spatial * weight).reshape(batch, channels, -1).permute(0, 2, 1)
