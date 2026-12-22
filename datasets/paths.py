"""Resolve local dataset layouts without changing model IDs or split membership."""

from pathlib import Path, PureWindowsPath

import numpy as np

ALIASES = {
    "DIOR_RSVG": ("DIOR_RSVG", "RSVG_DIOR"),
    "OPT_RSVG": ("OPT_RSVG", "RSVG_OPT"),
    "VRSBench_Ref": ("VRSBench_Ref",),
}
IMAGE_DIRS = {
    "DIOR_RSVG": "JPEGImages",
    "OPT_RSVG": "Image",
    "VRSBench_Ref": "Images_{split}",
}


def _unique(matches, option):
    paths = []
    for path in matches:
        if not any(path.samefile(other) for other in paths):
            paths.append(path)
    if len(paths) > 1:
        raise ValueError(
            f"Multiple matches. Specify {option} explicitly: {', '.join(map(str, paths))}"
        )
    return paths[0] if paths else None


def resolve_annotation(args, split):
    aliases = ALIASES[args.dataset]
    if getattr(args, "annotation", None):
        path = Path(args.annotation)
        if not path.is_file():
            raise FileNotFoundError(f"Missing annotation file: {path}")
        stem = path.stem
        if any(
            stem.startswith(name + "_")
            for dataset, names in ALIASES.items()
            if dataset != args.dataset
            for name in names
        ):
            raise ValueError(f"Expected {args.dataset} annotations, got {path}")
        for other in ("train", "val", "test"):
            if other != split and (stem == other or stem.endswith("_" + other)):
                raise ValueError(f"Expected {split} annotations, got {path}")
        return path

    root = Path(args.split_root)
    names = [f"{name}_{split}.pth" for name in aliases]
    candidates = [root / folder / file for folder in aliases for file in [*names, f"{split}.pth"]]
    candidates.extend(root / file for file in names)
    option = "--annotation" if hasattr(args, "annotation") else "--split-root"
    selected = _unique((p for p in candidates if p.is_file()), option)
    if selected is None:
        raise FileNotFoundError(
            f"No {args.dataset} {split} annotations under {root}. "
            f"Expected {candidates[0]}. Check {option}."
        )
    return selected


def _check_image_split(path, split):
    if any(
        part in {"Images_train", "Images_val", "Images_test"} and part != f"Images_{split}"
        for part in path.parts
    ):
        raise ValueError(f"Image path conflicts with {split}: {path}")


def _relative(record, split, source, index):
    if not isinstance(record, (list, tuple, np.ndarray)) or len(record) != 3:
        raise ValueError(f"Expected (filename, xyxy, phrase) in {source} at index {index}")
    filename = record[0]
    if not isinstance(filename, str):
        raise TypeError(f"Expected an image filename in {source} at index {index}")
    relative = Path(filename.replace("\\", "/"))
    if (
        not relative.parts
        or ".." in relative.parts
        or PureWindowsPath(filename).anchor
        or "\x00" in filename
    ):
        raise ValueError(f"Unsafe image path in {source} at index {index}: {filename!r}")
    _check_image_split(relative, split)
    return relative


def resolve_images(args, split, records, source):
    """Use one root covering every expression. Never skip missing images."""
    relative = [_relative(row, split, source, i) for i, row in enumerate(records)]
    distinct = dict.fromkeys(relative)
    if getattr(args, "image_dir", None):
        directory = Path(args.image_dir)
        _check_image_split(directory, split)
        candidates = [directory]
    else:
        root = Path(args.image_root)
        aliases = ALIASES[args.dataset]
        subdir = IMAGE_DIRS[args.dataset].format(split=split)
        subdirs = (
            (subdir, "") if args.dataset == "VRSBench_Ref" else (subdir, "", "Images", "images")
        )
        candidates = [root / folder / sub for folder in aliases for sub in subdirs]
        if all(p.parts[0] in aliases for p in distinct):
            candidates.append(root)

    matches, missing = [], []
    for directory in candidates:
        if not directory.is_dir():
            continue
        base = directory.resolve()
        for name in distinct:
            image = directory / name
            if base not in image.resolve().parents:
                raise ValueError(f"Image path escapes {directory}: {name}")
            if not image.is_file():
                missing.append(str(image))
                break
        else:
            matches.append(directory)
    option = "--image-dir" if hasattr(args, "image_dir") else "--data-root"
    chosen = _unique(matches, option)
    if chosen is None:
        detail = ", ".join(missing or map(str, candidates))
        raise FileNotFoundError(
            f"No complete image directory for {source}. Missing: {detail}. "
            f"Check {option}."
        )
    return chosen, [chosen / name for name in relative]
