"""Language-conditioned decoding with sparse visual sampling."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class FFN(nn.Module):
    def __init__(self, dim, hidden_dim=2048, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        return self.ln(x + self.net(x))


class DecoderLayer(nn.Module):
    """Refine each query using other queries, text, and sampled image features."""

    def __init__(self, dim, heads=8, points=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.points = points
        self.offset_scale = 0.1

        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_drop = nn.Dropout(dropout)
        self.self_norm = nn.LayerNorm(dim)

        self.text_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.text_drop = nn.Dropout(dropout)
        self.text_norm = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Conv2d(dim, dim, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Linear(dim, dim)
        self.visu_norm = nn.LayerNorm(dim)
        self.visu_drop = nn.Dropout(dropout)

        self.ffn = FFN(dim, dropout=dropout)
        self.ref_point_proj = nn.Linear(dim, 2)
        self.offset_proj = nn.Linear(dim, heads * points * 2)

    def _sample(self, feature_map, grid, num_queries):
        batch, _, height, width = feature_map.shape
        maps = feature_map.view(batch, self.heads, self.head_dim, height, width)
        maps = maps.unsqueeze(1).expand(-1, num_queries, -1, -1, -1, -1)
        maps = maps.reshape(-1, self.head_dim, height, width)
        samples = F.grid_sample(
            maps, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        samples = samples.squeeze(2).transpose(1, 2).contiguous()
        return samples.view(batch, num_queries, self.heads, self.points, self.head_dim)

    def _visual_attention(self, queries, visual, visual_pos):
        batch, num_queries, dim = queries.shape
        side = math.isqrt(visual.size(1))
        if side * side != visual.size(1):
            raise ValueError("Expected a square visual feature grid.")
        keys = (visual + visual_pos).transpose(1, 2).contiguous().view(batch, dim, side, side)
        values = visual.transpose(1, 2).contiguous().view(batch, dim, side, side)
        keys = self.k_proj(keys)
        values = self.v_proj(values)

        q = self.q_proj(queries).view(batch, num_queries, self.heads, self.head_dim)
        # One reference point per query, with separate offsets per head and point.
        reference = self.ref_point_proj(queries).sigmoid() * 2 - 1
        offsets = self.offset_proj(queries).view(batch, num_queries, self.heads, self.points, 2)
        grid = reference[:, :, None, None, :] + offsets.tanh() * self.offset_scale
        grid = grid.view(-1, 1, self.points, 2)
        sampled_k = self._sample(keys, grid, num_queries)
        sampled_v = self._sample(values, grid, num_queries)

        scores = torch.einsum("bqhd,bqhkd->bqhk", q, sampled_k) / math.sqrt(self.head_dim)
        attended = (scores.softmax(dim=-1).unsqueeze(-1) * sampled_v).sum(dim=-2)
        return self.out_proj(attended.reshape(batch, num_queries, dim))

    def forward(self, queries, query_pos, visual, visual_pos, text, text_padding):
        q = queries + query_pos
        update = self.self_attn(q, q, queries, need_weights=False)[0]
        queries = self.self_norm(queries + self.self_drop(update))

        update = self.text_attn(
            queries, text, text, key_padding_mask=text_padding, need_weights=False
        )[0]
        queries = self.text_norm(queries + self.text_drop(update))

        update = self._visual_attention(queries, visual, visual_pos)
        queries = self.visu_norm(queries + self.visu_drop(update))
        return self.ffn(queries)


class TSD(nn.Module):
    """Text-conditioned Sampling Decoder (TSD)."""

    def __init__(self, dim, depth, heads, points):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(dim, heads, points) for _ in range(depth))
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, queries, query_pos, visual, visual_pos, text, text_padding):
        """Return all layers as [depth, batch, queries, dim] for deep supervision."""
        outputs = []
        for layer in self.layers:
            queries = layer(queries, query_pos, visual, visual_pos, text, text_padding)
            outputs.append(self.out_norm(queries))
        return torch.stack(outputs, dim=0)
