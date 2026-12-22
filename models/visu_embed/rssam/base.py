# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for TCSG: only RemoteSAM's text feature extraction is retained.
"""Encoder-only RemoteSAM with local initialization and full-checkpoint support."""

import math
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel

from ...text import normalize_bert_buffers
from .backbone import MultiModalSwinTransformer


class _Encoder(nn.Module):
    """The nested module names match the original RemoteSAMv1 checkpoint."""

    def __init__(self, bert_path):
        super().__init__()
        if not (Path(bert_path) / "config.json").is_file():
            raise FileNotFoundError(f"Missing BERT configuration in {bert_path}")
        config = BertConfig.from_pretrained(
            bert_path, local_files_only=True, attn_implementation="eager"
        )
        if (config.hidden_size, config.num_hidden_layers, config.num_attention_heads) != (
            768,
            12,
            12,
        ) or config.position_embedding_type != "absolute":
            raise ValueError("RemoteSAM requires bert-base-uncased with absolute positions.")
        self.backbone = MultiModalSwinTransformer()
        self.text_encoder = BertModel(config)
        normalize_bert_buffers(self.text_encoder)
        self.text_encoder.pooler = None
        self.text_encoder.eval()

    def _text_features(self, ids, mask):
        # The original RemoteSAM BERT adds position embeddings before segment
        # embeddings and uses a finite additive mask for padded tokens.
        embed = self.text_encoder.embeddings
        positions = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        segments = torch.zeros_like(ids)
        x = embed.word_embeddings(ids) + embed.position_embeddings(positions)
        x = embed.dropout(embed.LayerNorm(x + embed.token_type_embeddings(segments)))
        bias = (1.0 - mask[:, None, None, :].to(x.dtype)) * -10000.0
        return self.text_encoder.encoder(x, attention_mask=bias, return_dict=False)[0]

    def forward(self, image, ids, mask):
        language = self._text_features(ids, mask)
        features = self.backbone(image, language.permute(0, 2, 1), mask.unsqueeze(-1))
        return features, language


def _resize_bias(table, target):
    """Interpolate relative position biases if the source used a different window."""
    old_side = math.isqrt(table.shape[0])
    new_side = math.isqrt(target.shape[0])
    if old_side * old_side != table.shape[0] or target.shape[1] != table.shape[1]:
        raise ValueError("Incompatible RemoteSAM relative position bias table.")
    grid = table.T.reshape(1, table.shape[1], old_side, old_side)
    grid = F.interpolate(grid, (new_side, new_side), mode="bicubic", align_corners=False)
    return grid.flatten(2).squeeze(0).T.contiguous()


def _load_pretrained(encoder, path, bert_path):
    from utils.checkpoint import read_state_dict

    state = read_state_dict(path)
    expected = encoder.state_dict()
    # TCSG uses the encoder only. The segmentation head and language pooler
    # have no counterparts in this model.
    unused_buffers = {
        "text_encoder.embeddings.position_ids",
        "text_encoder.embeddings.token_type_ids",
    }
    state = {
        key: value
        for key, value in state.items()
        if not key.startswith(("classifier.", "text_encoder.pooler.")) and key not in unused_buffers
    }
    for branch in ("csa1", "csa2"):
        prefix = f"backbone.cim.block.0.{branch}.m.attention."
        for suffix in ("weight", "bias"):
            old_key = f"{prefix}proj.{suffix}"
            if old_key in state:
                state.setdefault(f"{prefix}to_out.{suffix}", state.pop(old_key))

    for key, target in expected.items():
        if key.endswith("relative_position_index"):
            # Index grids depend only on the target window size.
            state[key] = target
        elif (
            key.endswith("relative_position_bias_table")
            and key in state
            and state[key].shape != target.shape
        ):
            state[key] = _resize_bias(state[key], target)
        elif key.endswith("num_batches_tracked"):
            state.setdefault(key, target)

    # Some exports omit the (frozen) BERT encoder entirely. Use local BERT
    # parameters for any omitted tensors, as in the original initialization.
    missing_text = [key for key in expected if key.startswith("text_encoder.") and key not in state]
    if missing_text:
        bert, info = BertModel.from_pretrained(
            bert_path,
            local_files_only=True,
            add_pooling_layer=False,
            attn_implementation="eager",
            output_loading_info=True,
        )
        source = bert.state_dict()
        for key in missing_text:
            name = key[len("text_encoder.") :]
            if name not in source or name in info["missing_keys"]:
                raise ValueError(f"Missing {key} in both RemoteSAM and local BERT.")
            state[key] = source[name]
        warnings.warn(
            f"Initialized {len(missing_text)} RemoteSAM text encoder tensors from local BERT.",
            stacklevel=2,
        )

    unexpected = sorted(state.keys() - expected.keys())
    if unexpected:
        warnings.warn(f"Ignoring additional RemoteSAM tensors: {unexpected}", stacklevel=2)
        for key in unexpected:
            del state[key]
    missing = sorted(expected.keys() - state.keys())
    if missing:
        raise ValueError(f"RemoteSAM checkpoint is missing encoder tensors: {missing}")
    encoder.load_state_dict(state, strict=True)


class RemoteSAM(nn.Module):
    """Expose four text-conditioned maps at strides 4, 8, 16 and 32."""

    def __init__(self, img_size, bert_weights, rsam_weights, *, pretrained=True):
        super().__init__()
        self.img_size = img_size
        self.rssam = _Encoder(bert_weights)
        if pretrained:
            _load_pretrained(self.rssam, rsam_weights, bert_weights)

    def forward(self, image, question, padding_mask):
        return self.rssam(image, question, padding_mask)
