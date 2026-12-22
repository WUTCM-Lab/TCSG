"""Checkpoint loading and saving utilities for TCSG."""

import argparse
import codecs
import hashlib
import inspect
import os
import pickle
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def _dataset_name(name):
    """Accept the two historical naming orders without conflating different benchmarks."""
    if not isinstance(name, str):
        raise TypeError("Invalid checkpoint dataset name.")
    key = name.casefold().replace("-", "_")
    return {
        "dior": "dior_rsvg",
        "rsvg_dior": "dior_rsvg",
        "opt": "opt_rsvg",
        "rsvg_opt": "opt_rsvg",
        "vrsbench": "vrsbench_ref",
    }.get(key, key)


@contextmanager
def _legacy_metadata():
    """Temporarily allow only the data types used in the training snapshots."""
    core = np._core if hasattr(np, "_core") else np.core
    allowed = [
        argparse.Namespace,
        codecs.encode,  # Numeric scalars saved by pickle protocol 2.
        np.dtype,
        core.multiarray.scalar,
        *(type(np.dtype(kind)) for kind in (np.float32, np.float64, np.int32, np.int64)),
    ]
    api = torch.serialization
    if hasattr(api, "safe_globals"):
        # PyTorch 2.6 added explicit pickle names for NumPy module aliases.
        if tuple(int(t) for t in torch.__version__.split(".")[:2]) >= (2, 6):
            allowed.extend(
                (core.multiarray.scalar, prefix + ".multiarray.scalar")
                for prefix in ("numpy.core", "numpy._core")
            )
        with api.safe_globals(allowed):
            yield
    elif hasattr(api, "add_safe_globals"):
        # PyTorch 2.4 has the list operations but no context manager.
        saved = list(api.get_safe_globals())
        try:
            api.add_safe_globals(allowed)
            yield
        finally:
            api.clear_safe_globals()
            api.add_safe_globals(saved)
    else:
        yield


def read_tensors(path):
    """Read tensor data on CPU. Use memory mapping only on supported PyTorch builds."""
    options = {"map_location": "cpu", "weights_only": True}
    if "mmap" in inspect.signature(torch.load).parameters and zipfile.is_zipfile(path):
        options["mmap"] = True
    return torch.load(path, **options)


def read_checkpoint(path, *, trusted=False):
    """Use restricted loading by default. Full legacy pickle requires explicit opt-in."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing weights: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    if trusted and not hasattr(torch.serialization, "add_safe_globals"):
        # PyTorch 2.0 cannot allowlist the argparse.Namespace in training snapshots.
        return torch.load(path, map_location="cpu", weights_only=False)
    try:
        with _legacy_metadata():
            return read_tensors(path)
    except pickle.UnpicklingError as exc:
        if not hasattr(torch.serialization, "add_safe_globals"):
            raise pickle.UnpicklingError(
                f"Restricted checkpoint loading failed for {path}. "
                "Check the file format and PyTorch version."
            ) from exc
        raise


def state_dict_from(checkpoint):
    """Extract one state dictionary. A uniform DDP prefix is unambiguous."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a mapping of model parameters.")
    if "model" in checkpoint and "state_dict" in checkpoint:
        raise ValueError("Ambiguous checkpoint contains both 'model' and 'state_dict'.")
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if (
        not isinstance(state, Mapping)
        or not state
        or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items())
    ):
        raise ValueError("Expected tensor weights under 'model', 'state_dict' or at the top level.")
    if all(k.startswith("module.") for k in state):
        return OrderedDict((k[7:], v) for k, v in state.items())
    return OrderedDict(state)


# https://huggingface.co/1e12Leon/RemoteSAM/blob/main/RemoteSAMv1.pth
_REMOTESAM_V1_SHA256 = "f85dfa044a527f096b9e41eacfe298040d52e77fca642f46dfe1226745e137e7"


def read_state_dict(path):
    """Read a pretrained encoder for training. Evaluation uses read_checkpoint."""
    path = Path(path)
    # Old PyTorch cannot allowlist the argparse.Namespace in the original
    # RemoteSAM archive. Only that exact upstream file may use legacy loading.
    if not hasattr(torch.serialization, "add_safe_globals") and path.stat().st_size == 2566704235:
        with path.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() == _REMOTESAM_V1_SHA256:
                source.seek(0)
                return state_dict_from(torch.load(source, map_location="cpu", weights_only=False))
    return state_dict_from(read_checkpoint(path))


def check_metadata(checkpoint, args):
    """Prevent accidental use of a different dataset with identical parameter shapes."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a checkpoint mapping.")
    config = checkpoint.get("args", {})
    if isinstance(config, argparse.Namespace):
        config = vars(config)
    if not isinstance(config, Mapping):
        raise TypeError("Invalid checkpoint configuration.")
    dataset = None
    for source in (checkpoint, config):
        if source.get("dataset") is not None:
            dataset = source["dataset"]
            if _dataset_name(dataset) != _dataset_name(args.dataset):
                raise ValueError(f"Checkpoint dataset={dataset!r}, expected {args.dataset!r}.")
    for key in (
        "imsize",
        "max_query_len",
        "num_queries",
        "dec_num",
        "dec_n_points",
        "backbone",
        "detr_enc_num",
        "triple_align",
        "model_type",
        "dilation",
        "position_embedding",
        "nheads",
        "pre_norm",
        "bert_enc_num",
    ):
        for source in (checkpoint, config):
            actual = source.get(key)
            if actual is not None and actual != getattr(args, key):
                raise ValueError(f"Checkpoint {key}={actual!r}, expected {getattr(args, key)!r}.")
    return dataset


def load_model_state(model, checkpoint, args):
    """Accept only canonical values for retired, deterministic BERT buffers."""
    check_metadata(checkpoint, args)
    state = state_dict_from(checkpoint)
    expected = model.state_dict()
    for prefix in ("textmodel.bert.embeddings.", "rsam.rssam.text_encoder.embeddings."):
        for name in ("position_ids", "token_type_ids"):
            key = prefix + name
            table = prefix + "position_embeddings.weight"
            if key not in state or key in expected or table not in expected:
                continue
            length = expected[table].shape[0]
            ref = torch.arange(length).view(1, length)
            if name == "token_type_ids":
                ref = torch.zeros_like(ref)
            if state[key].dtype != ref.dtype or not torch.equal(state[key].cpu(), ref):
                raise ValueError(f"Unexpected value in legacy BERT buffer {key}.")
            del state[key]
    # Some modules silently synthesize missing counters or cast dtypes,
    # even with strict=True. Require a complete, lossless state beforehand.
    missing = sorted(expected.keys() - state.keys())
    extra = sorted(state.keys() - expected.keys())
    if missing or extra:
        raise RuntimeError(f"Checkpoint key mismatch. Missing {missing}, unexpected {extra}.")
    for key, tensor in expected.items():
        actual = state[key]
        if actual.shape != tensor.shape or actual.dtype != tensor.dtype:
            raise RuntimeError(
                f"Checkpoint mismatch for {key}: got {tuple(actual.shape)} {actual.dtype}, "
                f"expected {tuple(tensor.shape)} {tensor.dtype}."
            )
    model.load_state_dict(state, strict=True)


def save_snapshot(snapshot, path):
    """Keep the previous snapshot intact if a write is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(snapshot, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
