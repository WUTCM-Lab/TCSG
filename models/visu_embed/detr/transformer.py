# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""DETR encoder with layer-wise access for interleaved cross-modal updates."""

import copy

import torch.nn.functional as F
from torch import nn


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.linear1 = nn.Linear(dim, feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(feedforward, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, visual, padding, pos):
        q = visual + pos
        update = self.self_attn(q, q, value=visual, key_padding_mask=padding)[0]
        visual = self.norm1(visual + self.dropout1(update))
        update = self.linear2(self.dropout(F.relu(self.linear1(visual))))
        return self.norm2(visual + self.dropout2(update))


class Encoder(nn.Module):
    def __init__(self, depth, dim, heads):
        super().__init__()
        layer = EncoderLayer(dim, heads)
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(depth))

    def forward(self, index, visual, padding, pos):
        return self.layers[index](visual, padding, pos)


class Transformer(nn.Module):
    def __init__(self, depth, dim, heads):
        super().__init__()
        self.encoder = Encoder(depth, dim, heads)
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, index, visual, padding, pos):
        return self.encoder(index, visual, padding, pos)
