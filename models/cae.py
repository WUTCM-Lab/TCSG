"""Joint attention over grounding queries, text tokens, and image tokens."""

import copy
import math

import torch
from torch import nn


class AlignmentLayer(nn.Module):
    """Project each stream separately, then attend over their concatenation."""

    def __init__(self, dim=256, text_dim=768, heads=8, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads

        self.norm_o = nn.LayerNorm(dim)
        self.in_object_q = nn.Linear(dim, dim)
        self.in_object_k = nn.Linear(dim, dim)
        self.in_object_v = nn.Linear(dim, dim)
        self.dropout_o = nn.Dropout(dropout)

        self.norm_v = nn.LayerNorm(dim)
        self.in_visual_q = nn.Linear(dim, dim)
        self.in_visual_k = nn.Linear(dim, dim)
        self.in_visual_v = nn.Linear(dim, dim)
        self.dropout_v = nn.Dropout(dropout)

        self.norm_t = nn.LayerNorm(text_dim)
        self.in_text_q = nn.Linear(text_dim, dim)
        self.in_text_k = nn.Linear(text_dim, dim)
        self.in_text_v = nn.Linear(text_dim, dim)
        self.dropout_t = nn.Dropout(dropout)

        self.out_object = nn.Linear(dim, dim)
        self.out_visual = nn.Linear(dim, dim)
        self.out_text = nn.Linear(dim, text_dim)

    def _join_heads(self, obj, text, visual):
        # [tokens, batch, dim] -> [batch * heads, tokens, head_dim]
        x = torch.cat((obj, text, visual), dim=0)
        return x.view(x.size(0), -1, self.head_dim).transpose(0, 1)

    def forward(self, queries, q_pos, text, text_padding, visual, v_pos, visual_padding):
        num_queries, batch, dim = queries.shape
        obj = self.norm_o(queries)
        txt = self.norm_t(text)
        vis = self.norm_v(visual)

        q = self._join_heads(
            self.in_object_q(obj + q_pos),
            self.in_text_q(txt),
            self.in_visual_q(vis + v_pos),
        )
        k = self._join_heads(
            self.in_object_k(obj + q_pos),
            self.in_text_k(txt),
            self.in_visual_k(vis + v_pos),
        )
        v = self._join_heads(self.in_object_v(obj), self.in_text_v(txt), self.in_visual_v(vis))

        query_padding = text_padding.new_zeros((batch, num_queries))
        padding = torch.cat((query_padding, text_padding, visual_padding), dim=1)
        padding = padding[:, None, :].expand(-1, self.heads, -1).reshape(batch * self.heads, 1, -1)
        bias = torch.zeros_like(padding, dtype=q.dtype).masked_fill_(padding, -torch.inf)
        scores = torch.baddbmm(bias, q / math.sqrt(self.head_dim), k.transpose(1, 2))
        # Apply a small perturbation to the attention logits.
        if self.training:
            scores = scores + torch.bernoulli(torch.full_like(scores, 0.1)) * -1e-12
        output = torch.bmm(scores.softmax(dim=-1), v)
        output = output.transpose(0, 1).contiguous().view(-1, batch, dim)
        out_obj, out_txt, out_vis = output.split((num_queries, text.size(0), visual.size(0)))
        queries = self.dropout_o(self.out_object(out_obj)) + queries
        visual = self.dropout_v(self.out_visual(out_vis)) + visual
        text = self.dropout_t(self.out_text(out_txt)) + text
        return queries, text, visual


class CAE(nn.Module):
    """Contextual Alignment Encoder (CAE), interleaved with DETR layers."""

    def __init__(self, depth, dim, text_dim, heads):
        super().__init__()
        layer = AlignmentLayer(dim, text_dim, heads)
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(depth))

    def forward(self, index, queries, q_pos, text, text_padding, visual, v_pos, visual_padding):
        return self.layers[index](queries, q_pos, text, text_padding, visual, v_pos, visual_padding)
