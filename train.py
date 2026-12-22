"""Train the TCSG main model on one benchmark."""

import json
from pathlib import Path

import torch
from configs import EXPERIMENTS, model_config, parse_args
from datasets import build_dataset
from engine import evaluate, make_loader, runtime, train_one_epoch
from models import build_model
from torch.nn.parallel import DistributedDataParallel
from utils.checkpoint import load_model_state, read_checkpoint, save_snapshot


def make_optimizer(model, args):
    groups = {"main": [], "vision": [], "text": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("visumodel."):
            group = "vision"
        elif name.startswith("textmodel."):
            group = "text"
        else:
            group = "main"
        groups[group].append(parameter)
    return torch.optim.AdamW(
        [
            {"params": groups["main"]},
            {"params": groups["vision"], "lr": args.lr_visu_cnn},
            {"params": groups["text"], "lr": args.lr_bert},
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def train(args, device):
    directory = Path(args.output_dir)
    latest = directory / "checkpoint_latest.pth"
    best = directory / "best_checkpoint.pth"
    log = directory / "train.jsonl"
    if not args.resume and any(p.exists() for p in (log, latest, best)):
        raise FileExistsError(
            "Existing run found. Use a fresh --output-dir or resume from its latest snapshot."
        )
    if args.resume and latest.exists() and Path(args.resume).resolve() != latest.resolve():
        raise ValueError("Use this directory's latest snapshot or specify a new --output-dir.")
    if args.rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(build_dataset("train", args), args, training=True)
    val_loader = make_loader(build_dataset("val", args), args, pad=True)
    net = build_model(args, pretrained=not args.resume)
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    expected = EXPERIMENTS[args.experiment].trainable_parameters
    if count != expected:
        raise ValueError(
            f"Expected {expected:,} trainable parameters, found {count:,}. Check BERT config."
        )
    start, best_accuracy = 0, -1.0
    if args.resume:
        snapshot = read_checkpoint(args.resume)
        required = {"optimizer", "lr_scheduler", "epoch", "best_accu", "tcsg_training_version"}
        if not required.issubset(snapshot) or snapshot["tcsg_training_version"] != 1:
            raise ValueError("--resume requires a full training snapshot from this release.")
        load_model_state(net, snapshot, args)
        start, best_accuracy = snapshot["epoch"] + 1, snapshot["best_accu"]
        if start >= args.epochs:
            raise ValueError(f"Snapshot already completed {start} epochs. Check --epochs.")
    net.to(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = net
    if args.world_size > 1:
        model = DistributedDataParallel(
            net,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    optimizer = make_optimizer(net, args)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lrdrop)
    if args.resume:
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["lr_scheduler"])
        del snapshot
    if args.rank == 0:
        print(
            f"{args.dataset} | {count:,} trainable parameters | "
            f"{args.world_size} processes x {args.samples_per_gpu} samples"
        )
        if args.world_size * args.samples_per_gpu != 4 * EXPERIMENTS[args.experiment].train_batch:
            print(
                "Global training batch differs from the reference run. Learning rates are unchanged."
            )
    for epoch in range(start, args.epochs):
        lr = optimizer.param_groups[0]["lr"]
        stats = train_one_epoch(model, train_loader, optimizer, device, args, epoch)
        scheduler.step()
        val = evaluate(model, val_loader, device, args, selection=True)
        accuracy = val["Pr@0.5"] / 100
        improved = accuracy > best_accuracy
        best_accuracy = max(best_accuracy, accuracy)
        if args.rank == 0:
            result = {
                "epoch": epoch,
                "lr": lr,
                "train": stats,
                "validation": val,
                "best_Pr@0.5": 100 * best_accuracy,
            }
            state = {
                "tcsg_training_version": 1,
                "epoch": epoch,
                "model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": scheduler.state_dict(),
                "args": model_config(args),
                "val_accu": accuracy,
                "best_accu": best_accuracy,
            }
            if improved:
                save_snapshot(state, best)
            save_snapshot(state, latest)
            line = json.dumps(result, allow_nan=False)
            print(line, flush=True)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")


if __name__ == "__main__":
    args = parse_args(training=True)
    with runtime(args) as device:
        train(args, device)
