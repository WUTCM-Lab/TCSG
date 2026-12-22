# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Dataset construction and batching for the three TCSG benchmarks."""

import torch
from utils.misc import NestedTensor

from .grounding import IMAGE_DIRS, SPLITS, GroundingDataset

__all__ = ["IMAGE_DIRS", "SPLITS", "GroundingDataset", "build_dataset", "collate_fn"]


def build_dataset(split, args):
    """Read the requested split in annotation order."""
    return GroundingDataset(split, args)


def collate_fn(batch):
    """Image masks mark padding. Text masks mark valid tokens."""
    images, padding, ids, attention, boxes, regions = zip(*batch)
    return (
        NestedTensor(torch.stack(images), torch.stack(padding)),
        NestedTensor(torch.stack(ids), torch.stack(attention)),
        torch.stack(boxes),
        torch.stack(regions),
    )
