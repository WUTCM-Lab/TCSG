"""Evaluate TCSG weights. The default counts each annotation once."""

import copy
import hashlib
import json
from pathlib import Path

import torch
from configs import EXPERIMENTS, parse_args
from datasets import build_dataset
from engine import make_loader, reduce_sum, runtime
from models import build_model
from tqdm import tqdm
from utils.box_utils import xywh2xyxy
from utils.checkpoint import load_model_state, read_checkpoint
from utils.metrics import batch_totals, summarize


@torch.no_grad()
def collect_boxes(model, dataset, args, device):
    """Restore sampler order so that any distributed padding follows the last record."""
    shards = (
        EXPERIMENTS[args.experiment].eval_world_size if args.match_log_sampling else args.world_size
    )
    if args.world_size not in (1, shards):
        raise ValueError(f"Expected 1 or {shards} processes for this sampling mode.")
    n = len(dataset)
    total = ((n + shards - 1) // shards) * shards if args.match_log_sampling else n
    # Each row has a single writer, including any appended sampler duplicates.
    rows = torch.zeros((total, 8), dtype=torch.float32)
    model.eval()
    for rank in range(args.rank, shards, args.world_size):
        part = copy.copy(args)
        part.world_size, part.rank = shards, rank
        loader = make_loader(dataset, part, pad=args.match_log_sampling)
        # Both samplers are unshuffled. Never join two shards into a single batch.
        expected = [i % n for i in range(rank, total, shards)]
        if list(loader.sampler) != expected:
            raise RuntimeError("Unexpected sampler order.")
        shard = rows[rank::shards]
        seen = 0
        for images, texts, targets, _ in tqdm(
            loader, desc=f"Evaluation {rank + 1}/{shards}", disable=args.rank != 0
        ):
            pred = model(images.to(device), texts.to(device)).cpu()
            if pred.shape != targets.shape or pred.dtype != torch.float32:
                raise ValueError("Expected one float32 box per expression.")
            count = len(targets)
            shard[seen : seen + count] = torch.cat([pred, targets], dim=1)
            seen += count
        if seen != len(expected):
            raise RuntimeError("A shard did not evaluate every assigned expression.")
    if args.world_size > 1:
        rows = reduce_sum(rows.to(device)).cpu()
    if not torch.isfinite(rows).all():
        raise ValueError("Non-finite predictions or targets.")
    return rows[:, :4].contiguous(), rows[:, 4:].contiguous()


def benchmark_report(pred, target, n):
    """Report the selected sampler, plus a count-once result from the same predictions."""
    if not 0 < n <= len(pred):
        raise ValueError("Invalid number of unpadded records.")
    metrics = summarize(batch_totals(pred, target))
    unique = summarize(batch_totals(pred[:n], target[:n]))
    corners = xywh2xyxy(target[:n])
    return {
        **metrics,
        "annotations": n,
        "padding": len(pred) - n,
        "unique": unique,
        "targets_outside_canvas": int(((corners < 0) | (corners > 1)).any(dim=1).sum()),
        "prediction_sha256": hashlib.sha256(pred.numpy().tobytes()).hexdigest(),
        "target_sha256": hashlib.sha256(target.numpy().tobytes()).hexdigest(),
    }


def run(args, device):
    if args.output and Path(args.output).exists():
        raise FileExistsError(f"Metrics file already exists: {args.output}")
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Missing TCSG weights: {args.checkpoint}")
    dataset = build_dataset(args.eval_set, args)
    if args.rank == 0:
        print(f"Annotations: {dataset.annotation_path} ({len(dataset):,} expressions)", flush=True)
        print(f"Images: {dataset.image_dir}", flush=True)
    model = build_model(args, pretrained=False)
    load_model_state(model, read_checkpoint(args.checkpoint, trusted=args.trusted_checkpoint), args)
    model.to(device)
    pred, target = collect_boxes(model, dataset, args, device)
    if not args.match_log_sampling and len(pred) != len(dataset):
        raise RuntimeError("Evaluation count differs from the number of annotations.")
    report = {
        "dataset": args.dataset,
        "split": args.eval_set,
        "checkpoint": Path(args.checkpoint).name,
        "world_size": args.world_size,
        "sampler_shards": EXPERIMENTS[args.experiment].eval_world_size
        if args.match_log_sampling
        else args.world_size,
        "batch_per_process": args.samples_per_gpu,
        "units": "percent",
        **benchmark_report(pred, target, len(dataset)),
    }
    if args.rank == 0:
        text = json.dumps(report, indent=2, allow_nan=False)
        print(text)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
    return report


if __name__ == "__main__":
    args = parse_args(training=False)
    with runtime(args) as device:
        run(args, device)
