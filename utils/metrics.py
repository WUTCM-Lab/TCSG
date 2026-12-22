"""Metrics for a single referred box per expression."""

import torch

from .box_utils import bbox_iou, xywh2xyxy


def batch_totals(predicted, target, *, selection=False):
    """Return count, hits, sum of IoUs, total intersection and total union."""
    if target.shape != predicted.shape or target.ndim != 2 or target.size(1) != 4:
        raise ValueError("Expected one predicted and one target box per expression.")
    pred = xywh2xyxy(predicted).clamp(0, 1)
    gt = xywh2xyxy(target)
    if not selection:
        gt = gt.clamp(0, 1)
    wh = (torch.minimum(pred[:, 2:], gt[:, 2:]) - torch.maximum(pred[:, :2], gt[:, :2])).clamp(
        min=0
    )
    intersection = wh[:, 0] * wh[:, 1]
    area_pred = (pred[:, 2:] - pred[:, :2]).clamp(min=0).prod(1)
    area_gt = (gt[:, 2:] - gt[:, :2]).clamp(min=0).prod(1)
    union = (area_pred + area_gt - intersection).clamp(min=1e-12)
    # Use unclipped target boxes for checkpoint selection.
    iou = bbox_iou(pred, gt) if selection else intersection / union
    return torch.stack(
        [
            iou.new_tensor(len(iou), dtype=torch.float64),
            (iou >= 0.5).sum().double(),
            iou.double().sum(),
            intersection.double().sum(),
            union.double().sum(),
        ]
    )


def summarize(totals):
    if not torch.isfinite(totals).all():
        raise ValueError("Non-finite evaluation totals. Check predictions and annotations.")
    n, hits, sum_iou, intersection, union = totals.tolist()
    if n == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    return {
        "samples": int(n),
        "hits": int(hits),
        "Pr@0.5": 100 * hits / n,
        "mIoU": 100 * sum_iou / n,
        "cumIoU": 100 * intersection / (union + 1e-12),
    }
