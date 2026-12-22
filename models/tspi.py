"""Initialize grounding queries from language and multi-scale image features."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class TSPI(nn.Module):
    """Text-conditioned Spatial Prior Initializer (TSPI)."""

    def __init__(self, grid_size, num_queries, dim=256, text_dim=768):
        super().__init__()
        self.grid_size = grid_size
        self.proj_v1 = nn.Conv2d(128, dim, 1)
        self.proj_v2 = nn.Conv2d(256, dim, 1)
        self.proj_v3 = nn.Conv2d(512, dim, 1)
        self.proj_v4 = nn.Conv2d(1024, dim, 1)
        self.proj_t1 = nn.Linear(text_dim, dim)

        self.t_queries = nn.Parameter(torch.randn(num_queries, dim))
        nn.init.normal_(self.t_queries, std=0.02)
        self.proj_c_sem = nn.Linear(grid_size * grid_size, dim)
        self.query_ln = nn.LayerNorm(dim)

    def _response(self, visual, semantic):
        visual = F.normalize(visual, dim=1)
        semantic = F.normalize(semantic, dim=1)[:, :, None, None]
        similarity = (visual * semantic).sum(dim=1, keepdim=True)
        return F.adaptive_avg_pool2d(similarity, self.grid_size)

    def forward(self, scales, tokens, padding):
        """Return [batch, queries, dim]. True in padding marks an ignored token."""
        tokens = self.proj_t1(tokens)
        scores = torch.einsum("bld,qd->blq", tokens, self.t_queries)
        scores = scores / math.sqrt(tokens.size(-1))
        weights = scores.masked_fill(padding.unsqueeze(-1), -1e9).softmax(dim=1)
        semantics = torch.einsum("blq,bld->bqd", weights, tokens)

        c1, c2, c3, c4 = scales
        queries = []
        for semantic in semantics.unbind(dim=1):
            m1 = self._response(self.proj_v1(c1), semantic)
            m2 = self._response(self.proj_v2(c2), semantic)
            m3 = self._response(self.proj_v3(c3), semantic)
            m4 = self._response(self.proj_v4(c4), semantic)
            response = 0.25 * m1 + 0.25 * m2 + 0.25 * m3 + 0.25 * m4
            queries.append(self.query_ln(self.proj_c_sem(response.flatten(2))))
        return torch.cat(queries, dim=1)
