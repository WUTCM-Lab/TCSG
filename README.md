Official PyTorch implementation of [Text-conditioned spatial guidance for remote sensing visual grounding](https://doi.org/10.1016/j.inffus.2026.104571).

Given a remote sensing image and a referring expression, TCSG predicts a single bounding box for the target object.

## Setup

Run all commands from the repository root. Install [PyTorch and torchvision](https://pytorch.org/get-started/previous-versions/) for your CUDA version, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
mkdir -p checkpoints pretrain_weights/bert-base-uncased
```

The reference environment uses Python 3.8.20, PyTorch 2.0.0, torchvision 0.15.0, CUDA 11.8 and Transformers 4.46.3.

Both evaluation and training use the BERT configuration and vocabulary. Save [config.json](https://huggingface.co/google-bert/bert-base-uncased/resolve/main/config.json) and [vocab.txt](https://huggingface.co/google-bert/bert-base-uncased/resolve/main/vocab.txt) in `pretrain_weights/bert-base-uncased/`.

## Datasets

Download the images from the dataset pages below and use the [annotations provided in this repository](RSVG-annotations.zip) for training and evaluation.

Set `DATA_ROOT` to the directory containing the image folders and extract the annotations there. If you open a new terminal, set `DATA_ROOT` again before running evaluation or training.

```bash
DATA_ROOT=./rec_data
python -m zipfile -e RSVG-annotations.zip "$DATA_ROOT"
```

The table lists paths relative to `DATA_ROOT`.

| Dataset | Image directory | Annotation file | Splits |
| --- | --- | --- | --- |
| [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch) | `RSVG_DIOR/JPEGImages/` | `data/RSVG_DIOR/RSVG_DIOR_<split>.pth` | train, val, test |
| [OPT-RSVG](https://github.com/like413/OPT-RSVG) | `RSVG_OPT/Image/` | `data/RSVG_OPT/RSVG_OPT_<split>.pth` | train, val, test |
| [VRSBench](https://github.com/lx709/VRSBench) | `VRSBench_Ref/Images_<split>/` | `data/VRSBench_Ref/VRSBench_Ref_<split>.pth` | train, val |

### VRSBench annotations

The VRSBench experiments in the paper used the per-image annotations. We also provide a separate TCSG checkpoint trained on the same images using the task-specific annotations.

Both sets of `.pth` files store boxes in pixel coordinates `[x_min, y_min, x_max, y_max]` for 512 × 512 images.

| Annotation directory | [VRSBench source files](https://huggingface.co/datasets/xiang709/VRSBench/tree/main) | Conversion to pixels |
| --- | --- | --- |
| `data/VRSBench_Ref/` (paper, default) | `Annotations_train.zip`, `Annotations_val.zip` | `obj_coord × 512` |
| `data/VRSBench_Ref_Alt/` | `VRSBench_train.json`, `VRSBench_EVAL_referring.json` | `coordinates × 512 / 100` |

The per-image files store `obj_coord` rounded to two decimal places. The task-specific JSON files use a 0–100 scale, as clarified in the [VRSBench note of June 11, 2026](https://github.com/lx709/VRSBench/commit/56e1ed1baabaaafef19b07fa937cfbdc1924e922). When generating the task-specific validation annotations, the [VRSBench script](https://github.com/lx709/VRSBench/blob/9245e487f0c3ae2e20713c3fcf1c20c49faee0e7/prepare_eval_all.ipynb) clips bounding boxes to the image boundaries and truncates the scaled coordinates to integers.

## Evaluation

Download the matching checkpoint from [Quark Drive](https://pan.quark.cn/s/69af40cee921?pwd=fVvP) (`TCSG_weights`, access code `fVvP`) and place it in `checkpoints/`. Each checkpoint includes the encoder weights.

Run the command for your dataset and annotation set on one GPU. Each command reports Pr@0.5, mIoU and cumIoU.

```bash
# DIOR-RSVG (test)
python eval.py --dataset dior --data-root "$DATA_ROOT" \
  --checkpoint checkpoints/tcsg_dior.pth

# OPT-RSVG (test)
python eval.py --dataset opt --data-root "$DATA_ROOT" \
  --checkpoint checkpoints/tcsg_opt.pth

# VRSBench (val, per-image annotations, paper setting)
python eval.py --dataset vrsbench --data-root "$DATA_ROOT" \
  --checkpoint checkpoints/tcsg_vrsbench.pth

# VRSBench (val, task-specific annotations)
python eval.py --dataset vrsbench --data-root "$DATA_ROOT" \
  --split-root "$DATA_ROOT/data/VRSBench_Ref_Alt" \
  --checkpoint checkpoints/tcsg_vrsbench_alt.pth
```

## Training

Download the following pretrained weights in addition to the BERT configuration and vocabulary listed under [Setup](#setup).

| Model | File relative to `pretrain_weights/` |
| --- | --- |
| [BERT](https://huggingface.co/google-bert/bert-base-uncased/tree/main) | `bert-base-uncased/model.safetensors` |
| [DETR](https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth) | `detr-r50-e632da11.pth` |
| [RemoteSAM](https://huggingface.co/1e12Leon/RemoteSAM/blob/main/RemoteSAMv1.pth) | `RemoteSAMv1.pth` |

```bash
# DIOR-RSVG
torchrun --standalone --nproc_per_node=4 train.py \
  --dataset dior --data-root "$DATA_ROOT"

# OPT-RSVG
torchrun --standalone --nproc_per_node=4 train.py \
  --dataset opt --data-root "$DATA_ROOT"

# VRSBench (per-image annotations, paper setting)
torchrun --standalone --nproc_per_node=4 train.py \
  --dataset vrsbench --data-root "$DATA_ROOT"

# VRSBench (task-specific annotations)
torchrun --standalone --nproc_per_node=4 train.py \
  --dataset vrsbench --data-root "$DATA_ROOT" \
  --split-root "$DATA_ROOT/data/VRSBench_Ref_Alt" \
  --output-dir outputs/vrsbench_alt
```

Training writes `train.jsonl`, `best_checkpoint.pth` and `checkpoint_latest.pth` to `outputs/<dataset>/` by default. The last command saves its outputs separately in `outputs/vrsbench_alt/`.

## Acknowledgments

We thank the authors of [DETR](https://github.com/facebookresearch/detr), [BERT](https://github.com/google-research/bert), [Swin Transformer](https://github.com/microsoft/Swin-Transformer), [LAVT](https://github.com/yz93/LAVT-RIS), [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) and [SegVG](https://github.com/WeitaiKang/SegVG) for sharing their implementations.
