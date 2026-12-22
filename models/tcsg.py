"""TCSG for referring expression grounding in remote sensing images."""

import torch
import torch.nn.functional as F
from configs import MODEL
from torch import nn

from .cae import CAE
from .text import TextEncoder
from .tsd import TSD
from .tspi import TSPI
from .visu_embed import build_rsam
from .visu_embed.detr import DETR


class PredictionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(in_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, out_dim),
            ]
        )

    def forward(self, x):
        x = F.relu(self.layers[0](x))
        x = F.relu(self.layers[1](x))
        return self.layers[2](x)


class TCSG(nn.Module):
    """Ground one expression per image. Query 0 predicts the target box."""

    def __init__(self, args, *, pretrained=True):
        super().__init__()
        for name, value in MODEL.items():
            if getattr(args, name, value) != value:
                raise ValueError(f"TCSG requires {name}={value!r}.")
        if pretrained and not (
            getattr(args, "rsam_model", None) and getattr(args, "detr_model", None)
        ):
            raise ValueError(
                "Training requires RemoteSAM and DETR weights. For a complete "
                "TCSG checkpoint, build with pretrained=False before loading it."
            )
        dim, text_dim, heads = (
            MODEL["vl_hidden_dim"],
            MODEL["hidden_txt"],
            MODEL["nheads"],
        )
        depth, num_queries = MODEL["detr_enc_num"], MODEL["num_queries"]
        self.rsam = build_rsam(args, pretrained=pretrained)
        self.query_generator = TSPI(args.imsize // 32, num_queries, dim, text_dim)
        self.visumodel = DETR(depth, dim, heads, args.detr_model if pretrained else None)
        self.textmodel = TextEncoder(args.bert_model, pretrained=pretrained)

        self.tgt_pos = nn.Embedding(num_queries, dim)
        self.deepfuse = CAE(depth, dim, text_dim, heads)
        self.visu_proj = nn.Linear(dim, dim)
        self.text_proj = nn.Linear(text_dim, dim)
        self.object_proj = nn.Linear(dim, dim)

        self.dec_pos = nn.Embedding(num_queries, dim)
        self.decoder = TSD(dim, depth=MODEL["dec_num"], heads=heads, points=MODEL["dec_n_points"])
        self.bbox_embed = PredictionHead(dim, dim, 4)
        self.seg_embed = PredictionHead(dim * 2, dim, 1)

    def _region_logits(self, states, visual):
        # Pair each auxiliary query with every visual token at every decoder layer.
        layers, queries, batch, dim = states.shape
        num_tokens = visual.size(1)
        features = visual.transpose(0, 1).view(1, 1, num_tokens, batch, dim)
        features = features.expand(layers, queries, num_tokens, batch, dim)
        states = states.unsqueeze(2).expand_as(features)
        logits = self.seg_embed(torch.cat((states, features), dim=-1))
        return logits.squeeze(-1).permute(0, 1, 3, 2)

    def forward(self, img_data, text_data):
        """Return normalized (cx, cy, w, h) boxes of shape [B, 4] in evaluation.

        Training returns per-layer boxes [4, B, 4] and auxiliary region logits
        [4, 4, B, H*W]. The first dimension indexes decoder layers.
        """
        batch = img_data.tensors.size(0)
        text, text_padding = self.textmodel(text_data)
        scales, _ = self.rsam(img_data.tensors, text_data.tensors, text_data.mask)
        queries = self.query_generator(scales, text, text_padding)
        visual, visual_padding, visual_pos = self.visumodel(img_data)

        # The encoder and joint attention use sequence-first tensors.
        queries = queries.transpose(0, 1)
        query_pos = self.tgt_pos.weight.unsqueeze(1).repeat(1, batch, 1)
        text = text.transpose(0, 1)
        for index in range(len(self.deepfuse.layers)):
            visual = self.visumodel.encode_layer(index, visual, visual_padding, visual_pos)
            queries, text, visual = self.deepfuse(
                index,
                queries,
                query_pos,
                text,
                text_padding,
                visual,
                visual_pos,
                visual_padding,
            )

        # The sparse decoder uses batch-first tensors.
        visual = self.visu_proj(visual.transpose(0, 1))
        text = self.text_proj(text.transpose(0, 1))
        queries = self.object_proj(queries.transpose(0, 1) + query_pos.transpose(0, 1))
        decoder_pos = self.dec_pos.weight.unsqueeze(0).repeat(batch, 1, 1)
        states = self.decoder(
            queries, decoder_pos, visual, visual_pos.transpose(0, 1), text, text_padding
        ).transpose(1, 2)
        boxes = self.bbox_embed(states[:, 0]).sigmoid()
        if self.training:
            return boxes, self._region_logits(states[:, 1:], visual)
        return boxes[-1]
