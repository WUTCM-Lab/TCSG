"""Box conversions and overlaps in continuous image coordinates."""

from __future__ import annotations

import torch
from torch import Tensor
from torchvision.ops.boxes import box_area


def xywh2xyxy(x: Tensor) -> Tensor:
    """Convert center x, center y, width and height to opposite corners."""
    cx, cy, w, h = x.unbind(-1)
    return torch.stack((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), -1)


def xyxy2xywh(x: Tensor) -> Tensor:
    """Convert opposite corners to center x, center y, width and height."""
    x0, y0, x1, y1 = x.unbind(-1)
    return torch.stack(((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0), -1)


def bbox_iou(box1: Tensor, box2: Tensor, x1y1x2y2: bool = True) -> Tensor:
    """IoU for aligned pairs of boxes, returning one score per pair."""
    if not x1y1x2y2:
        box1, box2 = xywh2xyxy(box1), xywh2xyxy(box2)
    lt = torch.maximum(box1[:, :2], box2[:, :2])
    rb = torch.minimum(box1[:, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    intersection = wh[:, 0] * wh[:, 1]
    return intersection / (box_area(box1) + box_area(box2) - intersection + 1e-16)


def box_iou(boxes1: Tensor, boxes2: Tensor) -> tuple[Tensor, Tensor]:
    """Pairwise IoU and union area for N and M boxes in xyxy format."""
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    union = box_area(boxes1)[:, None] + box_area(boxes2) - intersection
    return intersection / union, union


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Pairwise generalized IoU for boxes in xyxy format."""
    if not (boxes1[:, 2:] >= boxes1[:, :2]).all() or not (boxes2[:, 2:] >= boxes2[:, :2]).all():
        raise ValueError("Expected ordered, finite xyxy box coordinates")
    iou, union = box_iou(boxes1, boxes2)
    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[:, :, 0] * wh[:, :, 1]
    return iou - (area - union) / area
