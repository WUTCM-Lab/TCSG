"""Image and target transforms for referring expressions."""

import random

import torch
from torchvision.transforms import RandomCrop
from torchvision.transforms import functional as F
from utils.box_utils import box_iou, xyxy2xywh

# Short-side resize choices and minimum crop side for each training set.
_CROP = {
    "DIOR_RSVG": ((750, 700, 650, 600, 550, 500), 480),
    "OPT_RSVG": ((750, 700, 650, 600, 550), 512),
    "VRSBench_Ref": ((500, 450, 400), 384),
}
_DIRECTION_WORDS = ("left", "right", "top", "bottom", "middle")


def _resize(image, box, sizes, *, short_side=False):
    width, height = image.size
    side = min(width, height) if short_side else max(width, height)
    ratio = random.choice(sizes) / side
    new_h, new_w = round(height * ratio), round(width * ratio)
    scale = box.new_tensor([new_w / width, new_h / height] * 2)
    return F.resize(image, (new_h, new_w)), box * scale


def _crop(image, box, min_size, max_size):
    """Accept a crop if at least half the original target area remains."""
    for _ in range(20):
        width = random.randint(min_size, min(image.width, max_size))
        height = random.randint(min_size, min(image.height, max_size))
        top, left, h, w = RandomCrop.get_params(image, [height, width])
        origin = box.new_tensor([left, top, left, top])
        corners = (box - origin).view(2, 2)
        clipped = torch.min(corners, box.new_tensor([w, h])).clamp(min=0).flatten()
        iou, _ = box_iou((clipped + origin).view(1, 4), box.view(1, 4))
        if iou.item() >= 0.5:
            return F.crop(image, top, left, h, w), clipped
    return image, box


def _normalize_and_pad(image, box, size, translate):
    pixels = F.normalize(F.to_tensor(image), mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    h, w = pixels.shape[-2:]
    dh, dw = size - h, size - w
    top = random.randint(0, dh) if translate else dh // 2
    left = random.randint(0, dw) if translate else dw // 2
    output = pixels.new_zeros((3, size, size))
    padding = torch.ones((size, size), dtype=torch.bool)
    output[:, top : top + h, left : left + w] = pixels
    padding[top : top + h, left : left + w] = False

    # Use integer coordinates for the auxiliary mask and floating-point coordinates for box regression.
    translated = box + box.new_tensor([left, top, left, top])
    x0, y0, x1, y1 = map(int, translated)
    region = pixels.new_zeros((size, size))
    region[y0:y1, x0:x1] = 1
    return output, padding, xyxy2xywh(translated) / size, region


class GroundingTransform:
    """Apply identical geometry to the image, box and auxiliary region."""

    def __init__(self, split, args):
        self.size = args.imsize
        self.training = split == "train"
        self.crop_sizes, self.min_crop = _CROP[args.dataset]
        self.crop_probability = 0.5 if self.training and args.aug_crop else 0.0
        self.translate = self.training and args.aug_translate
        num_scales = 8 if self.training and args.aug_scale else 1
        self.scales = tuple(self.size - 32 * i for i in range(num_scales))

    def __call__(self, image, box, phrase):
        # Cropping could invalidate phrases that refer to absolute position.
        if (
            self.training
            and not any(word in phrase for word in _DIRECTION_WORDS)
            and random.random() < self.crop_probability
        ):
            image, box = _resize(image, box, self.crop_sizes, short_side=True)
            image, box = _crop(image, box, self.min_crop, self.crop_sizes[0])
        image, box = _resize(image, box, self.scales)
        return _normalize_and_pad(image, box, self.size, self.translate)
