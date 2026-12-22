"""Batch tensors and the corresponding spatial or token masks."""

from typing import NamedTuple

import torch


class NestedTensor(NamedTuple):
    tensors: torch.Tensor
    mask: torch.Tensor

    def to(self, device, non_blocking=False):
        return NestedTensor(
            self.tensors.to(device, non_blocking=non_blocking),
            self.mask.to(device, non_blocking=non_blocking),
        )

    def decompose(self):
        return self.tensors, self.mask
