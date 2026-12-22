# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Word features from the last three BERT encoder layers."""

from pathlib import Path

import torch
from torch import nn
from transformers import BertConfig, BertModel


def normalize_bert_buffers(bert):
    """Keep deterministic indices out of the state dictionary on older Transformers."""
    embeddings = bert.embeddings
    buffers = dict(embeddings.named_buffers(recurse=False))
    for name in ("position_ids", "token_type_ids"):
        if name in buffers:
            embeddings.register_buffer(name, buffers[name], persistent=False)


class TextEncoder(nn.Module):
    def __init__(self, directory, *, pretrained):
        super().__init__()
        directory = Path(directory)
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(f"Missing BERT configuration in {directory}")
        config = BertConfig.from_pretrained(
            directory,
            local_files_only=True,
            output_hidden_states=True,
            attn_implementation="eager",
        )
        if (
            config.hidden_size,
            config.num_hidden_layers,
            config.num_attention_heads,
        ) != (
            768,
            12,
            12,
        ):
            raise ValueError("TCSG requires a BERT-base-uncased configuration.")
        if pretrained:
            self.bert, info = BertModel.from_pretrained(
                directory,
                config=config,
                local_files_only=True,
                attn_implementation="eager",
                output_loading_info=True,
            )
            missing = [k for k in info["missing_keys"] if not k.startswith("pooler.")]
            if missing:
                raise RuntimeError(f"Missing BERT encoder parameters in {directory}: {missing}")
        else:
            self.bert = BertModel(config)
        normalize_bert_buffers(self.bert)
        self.bert.pooler.requires_grad_(False)

    def forward(self, text):
        states = self.bert(
            text.tensors,
            attention_mask=text.mask,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states
        return torch.stack(states[-3:], dim=1).mean(dim=1), ~text.mask.bool()
