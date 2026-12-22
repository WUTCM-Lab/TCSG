import os
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
from datasets import collate_fn
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from utils.loss_utils import grounding_loss
from utils.metrics import batch_totals, summarize


@contextmanager
def runtime(args):
    """Set up one CPU or GPU process, optionally launched by torchrun."""
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu."
            )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if args.world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        seed = args.seed + args.rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        yield device
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def make_loader(dataset, args, *, training=False, pad=False):
    if training or pad:
        sampler = DistributedSampler(
            dataset, num_replicas=args.world_size, rank=args.rank, shuffle=training
        )
    else:
        # Uneven shards are safe for evaluation. Only the final sums are reduced.
        sampler = range(args.rank, len(dataset), args.world_size)
    return DataLoader(
        dataset,
        batch_size=args.samples_per_gpu,
        sampler=sampler,
        drop_last=training,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
        collate_fn=collate_fn,
    )


def reduce_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def train_one_epoch(model, loader, optimizer, device, args, epoch):
    model.train()
    if not len(loader):
        raise ValueError(
            "No full training batches. Check dataset length, world size and batch size."
        )
    loader.sampler.set_epoch(epoch)
    progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}", disable=args.rank != 0)
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    for step, batch in enumerate(progress):
        images, texts, targets, regions = [x.to(device, non_blocking=True) for x in batch]
        optimizer.zero_grad(set_to_none=True)
        boxes, masks = model(images, texts)
        losses = grounding_loss(boxes, targets, masks, regions)
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise FloatingPointError(
                f"Non-finite loss on rank {args.rank}, epoch {epoch}, batch {step}."
            )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
        optimizer.step()
        totals += torch.stack([total, *losses.values()]).detach().double()
        if step % 100 == 0 and args.rank == 0:
            progress.set_postfix(loss=f"{total.item():.4f}")
    means = reduce_sum(totals) / (len(loader) * args.world_size)
    return dict(zip(("loss", *losses), means.tolist()))


@torch.no_grad()
def evaluate(model, loader, device, args, *, selection=False):
    model.eval()
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    for images, texts, targets, _ in tqdm(
        loader, desc="Validation" if selection else "Evaluation", disable=args.rank != 0
    ):
        pred = model(images.to(device), texts.to(device))
        if selection:
            values = batch_totals(pred, targets.to(device), selection=True)
        else:
            # Compute geometric metrics on CPU in FP32.
            values = batch_totals(pred.cpu(), targets)
        totals += values.to(device)
    return summarize(reduce_sum(totals))
