"""The three main experiments. All model and training settings live here."""

import argparse
from pathlib import Path
from typing import NamedTuple


class Experiment(NamedTuple):
    dataset: str
    imsize: int
    train_batch: int
    eval_batch: int
    split: str
    eval_world_size: int
    trainable_parameters: int


EXPERIMENTS = {
    "dior": Experiment("DIOR_RSVG", 800, 10, 1, "test", 1, 157390861),
    "opt": Experiment("OPT_RSVG", 800, 10, 10, "test", 4, 157390861),
    "vrsbench": Experiment("VRSBench_Ref", 512, 8, 8, "val", 3, 157296397),
}

# Fixed architectural settings. The legacy model_type identifies the prior encoder.
MODEL = dict(
    model_type="RemoteSAM",
    backbone="resnet50",
    dilation=False,
    position_embedding="sine",
    hidden_dim=256,
    nheads=8,
    dim_feedforward=2048,
    dropout=0.1,
    pre_norm=False,
    detr_enc_num=6,
    hidden_txt=768,
    bert_enc_num=12,
    vl_hidden_dim=256,
    num_queries=5,
    dec_num=4,
    dec_n_points=4,
    triple_align=True,
    max_query_len=20,
)
TRAIN = dict(
    epochs=75,
    lrdrop=50,
    lr=1e-4,
    lr_visu_cnn=5e-5,
    lr_bert=5e-5,
    weight_decay=1e-4,
    clip_max_norm=0.1,
    seed=42,
    aug_crop=True,
    aug_scale=True,
    aug_translate=True,
)


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return int(value)


def parse_args(training, argv=None):
    action = "Train" if training else "Evaluate"
    p = argparse.ArgumentParser(
        description=f"{action} TCSG on one of the three benchmarks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", choices=EXPERIMENTS, required=True)
    p.add_argument("--data-root", default="data", help="Root of the three image directories.")
    p.add_argument("--split-root", help="Annotation root. Defaults to DATA_ROOT/data.")
    p.add_argument(
        "--bert-model", default="pretrain_weights/bert-base-uncased", help="Local BERT directory."
    )
    p.add_argument(
        "--batch-size",
        type=positive,
        help="Per-process batch size. Defaults to the dataset preset.",
    )
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers per process.")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument(
        "--trusted-annotations",
        action="store_true",
        help="Allow pickle in legacy annotation files from a trusted source only.",
    )
    if training:
        p.add_argument("--detr-model", default="pretrain_weights/detr-r50-e632da11.pth")
        p.add_argument("--rsam-model", default="pretrain_weights/RemoteSAMv1.pth")
        p.add_argument("--output-dir", help="New run directory. Defaults to outputs/DATASET.")
        p.add_argument("--resume", help="Resume a full training snapshot written by this release.")
        p.add_argument(
            "--epochs", type=positive, default=TRAIN["epochs"], help="Total training epochs."
        )
    else:
        p.add_argument(
            "--checkpoint", required=True, help="Full TCSG weights for the selected dataset."
        )
        p.add_argument(
            "--trusted-checkpoint",
            action="store_true",
            help="For your own legacy training snapshot on PyTorch <2.4 only. Allows pickle.",
        )
        p.add_argument("--image-dir", help="Exact image directory for this evaluation split.")
        p.add_argument("--annotation", help="Exact annotation file for this evaluation split.")
        p.add_argument("--output", help="Optional new JSON file for the metrics.")
        p.add_argument(
            "--match-log-sampling",
            action="store_true",
            help="Replay the original shards and padding, serially on one device or via torchrun.",
        )
    cli = p.parse_args(argv)
    if cli.workers < 0:
        p.error("--workers cannot be negative")
    key = cli.dataset
    exp = EXPERIMENTS[key]
    opts = {**MODEL, **TRAIN, **vars(cli)}
    opts.update(
        experiment=key,
        dataset=exp.dataset,
        imsize=exp.imsize,
        eval_set=exp.split,
        samples_per_gpu=cli.batch_size or (exp.train_batch if training else exp.eval_batch),
        image_root=cli.data_root,
        split_root=cli.split_root or str(Path(cli.data_root) / "data"),
    )
    if training:
        opts["output_dir"] = cli.output_dir or str(Path("outputs") / key)
    else:
        opts.update(
            aug_crop=False, aug_scale=False, aug_translate=False, detr_model=None, rsam_model=None
        )
    return argparse.Namespace(**opts)


def model_config(args):
    return {name: getattr(args, name) for name in (*MODEL, "dataset", "imsize")}
