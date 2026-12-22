"""Each annotation contains an image filename, a pixel xyxy box and a phrase."""

import pickle
import warnings

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import BertTokenizer

from .paths import IMAGE_DIRS, resolve_annotation, resolve_images
from .transforms import GroundingTransform

__all__ = ["IMAGE_DIRS", "SPLITS", "GroundingDataset"]

SPLITS = {
    "DIOR_RSVG": ("train", "val", "test"),
    "OPT_RSVG": ("train", "val", "test"),
    "VRSBench_Ref": ("train", "val"),
}


def _load_annotations(path, trusted):
    try:
        records = torch.load(path, map_location="cpu", weights_only=not trusted)
    except pickle.UnpicklingError as error:
        if trusted:
            raise
        raise ValueError(
            f"Restricted annotation loading failed for {path}. "
            "For legacy pickle annotations, use --trusted-annotations only if "
            "you trust the file's source."
        ) from error
    if not isinstance(records, (list, tuple, np.ndarray)) or len(records) == 0:
        raise ValueError(f"Expected a nonempty sequence of annotations in {path}")
    return records


def _encode(phrase, tokenizer, length):
    """Use the original uncased WordPiece sequence and zero padding."""
    parts = phrase.strip().rsplit(" ||| ", 1)
    first = tokenizer.tokenize(parts[0])
    second = tokenizer.tokenize(parts[1]) if len(parts) == 2 else []
    if second:
        while len(first) + len(second) > length - 3:
            (first if len(first) > len(second) else second).pop()
    else:
        first = first[: length - 2]
    tokens = ["[CLS]", *first, "[SEP]"]
    if second:
        tokens.extend([*second, "[SEP]"])
    ids = tokenizer.convert_tokens_to_ids(tokens)
    padding = length - len(ids)
    return (
        torch.tensor(ids + [0] * padding, dtype=torch.long),
        torch.tensor([1] * len(ids) + [0] * padding, dtype=torch.long),
    )


class GroundingDataset(Dataset):
    """Return one sample per expression without filtering or reordering."""

    def __init__(self, split, args):
        name = args.dataset
        if name not in SPLITS:
            raise ValueError(f"Unknown dataset {name!r}. Choose from {tuple(SPLITS)}")
        if split not in SPLITS[name]:
            raise ValueError(f"Unknown split {split!r} for {name}. Choose from {SPLITS[name]}")
        self.annotation_path = resolve_annotation(args, split)
        self.records = _load_annotations(
            self.annotation_path, trusted=getattr(args, "trusted_annotations", False)
        )
        self.image_dir, self.image_paths = resolve_images(
            args, split, self.records, self.annotation_path
        )
        self.transform = GroundingTransform(split, args)
        self.length = args.max_query_len
        if self.length < 3:
            raise ValueError("max_query_len must be at least 3")
        self.tokenizer = BertTokenizer.from_pretrained(
            str(args.bert_model), do_lower_case=True, local_files_only=True
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        source = f"{self.annotation_path} at index {index}"
        _, coords, phrase = record
        if not isinstance(phrase, str):
            raise TypeError(f"Expected a phrase as a string in {source}")
        try:
            box = torch.as_tensor(np.asarray(coords, dtype=np.float32))
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid box coordinates in {source}") from error
        if box.shape != (4,) or not torch.isfinite(box).all() or (box[2:] < box[:2]).any():
            raise ValueError(f"Expected four finite, ordered xyxy coordinates in {source}")
        with Image.open(self.image_paths[index]) as opened:
            image = opened.convert("RGB")
        if box[0] < 0 or box[1] < 0 or box[2] > image.width or box[3] > image.height:
            warnings.warn(
                "Some targets extend outside the image. Raw box coordinates are preserved.",
                stacklevel=2,
            )
        phrase = phrase.lower()
        if phrase.endswith("."):
            phrase = phrase[:-1]
        image, padding, target, region = self.transform(image, box, phrase)
        ids, attention = _encode(phrase, self.tokenizer, self.length)
        return image, padding, ids, attention, target, region
