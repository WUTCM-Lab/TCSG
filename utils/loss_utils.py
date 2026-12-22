"""TCSG deep supervision for the grounding and region queries."""

import math

import torch.nn.functional as F

from .box_utils import generalized_box_iou, xywh2xyxy


def grounding_loss(boxes, target, masks, regions):
    """Sum over decoder layers and auxiliary queries, then normalize by batch size.

    boxes: [layers, batch, 4] in normalized center/size coordinates
    target: [batch, 4]
    masks: [layers, region_queries, batch, spatial_tokens], before sigmoid
    regions: [batch, height, width], rectangular masks derived from the targets
    """
    layers, queries, batch, tokens = masks.shape
    side = math.isqrt(tokens)
    if side**2 != tokens or boxes.shape != (layers, batch, 4):
        raise ValueError("Incompatible decoder box or region outputs.")
    predicted = boxes.reshape(-1, 4)
    targets = target.repeat(layers, 1)
    l1 = F.l1_loss(predicted, targets, reduction="none").view(layers, batch, 4)
    giou = generalized_box_iou(xywh2xyxy(predicted), xywh2xyxy(targets))
    giou_loss = 1 - giou.diagonal().view(layers, batch)

    logits = F.interpolate(
        masks.reshape(layers * queries, batch, side, side),
        size=regions.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    prob = logits.reshape(layers * queries * batch, -1).sigmoid()
    labels = regions.float().flatten(1).repeat(layers * queries, 1)
    bce = F.binary_cross_entropy(prob, labels, reduction="none")
    p_t = prob * labels + (1 - prob) * (1 - labels)
    alpha = 0.25 * labels + 0.75 * (1 - labels)
    focal = (alpha * (bce * (1 - p_t).square())).mean(dim=-1)

    overlap = (prob * labels).sum(dim=-1)
    area = labels.sum(dim=-1)
    dice = 1 - (2 * overlap + 1e-8) / ((prob + labels).sum(dim=-1) + 1e-8)
    # Gradients from the box losses also flow through this region quality term.
    quality_weight = 1 + (1 - overlap / area.clamp(min=1)).square()
    box_weight = quality_weight.view(layers, queries, batch).mean(dim=1)
    return {
        "BCEloss": focal.sum() / batch,
        "DICEloss": (dice * quality_weight).sum() / batch,
        "loss_bbox": (l1 * box_weight.unsqueeze(-1)).sum() / batch * 5.0,
        "loss_giou": (giou_loss * box_weight).sum() / batch * 2.0,
    }
