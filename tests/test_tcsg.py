"""Fast CPU checks with synthetic tensors. No downloads or trained weights."""

import tempfile
import unittest
from pathlib import Path

import torch
from configs import EXPERIMENTS, parse_args
from datasets import build_dataset, collate_fn
from engine import make_loader
from models import build_model
from models.tsd import TSD
from models.tspi import TSPI
from PIL import Image
from transformers import BertConfig
from utils.box_utils import xyxy2xywh
from utils.checkpoint import load_model_state, read_checkpoint, save_snapshot
from utils.loss_utils import grounding_loss
from utils.metrics import batch_totals, summarize


def preset(name):
    return parse_args(False, ["--dataset", name, "--checkpoint", "test.pth", "--device", "cpu"])


class TestTCSG(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_data_layout_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bert = root / "bert"
            BertConfig().save_pretrained(bert)
            (bert / "vocab.txt").write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\nroof\n", encoding="utf-8"
            )
            for name, folder in (
                ("dior", "JPEGImages"),
                ("opt", "Image"),
                ("vrsbench", "Images_val"),
            ):
                args = preset(name)
                args.bert_model = str(bert)
                args.image_root = str(root)
                args.split_root = str(root / "data")
                images = root / args.dataset / folder
                splits = root / "data" / args.dataset
                images.mkdir(parents=True)
                splits.mkdir(parents=True)
                Image.new("RGB", (80, 40)).save(images / "sample.png")
                torch.save(
                    [("sample.png", [20, 10, 60, 30], "The roof.")],
                    splits / f"{args.dataset}_{args.eval_set}.pth",
                )
                sample = build_dataset(args.eval_set, args)[0]
                image, text, boxes, regions = collate_fn([sample])
                self.assertEqual(image.tensors.shape, (1, 3, args.imsize, args.imsize))
                self.assertEqual(text.tensors[0, :4].tolist(), [2, 5, 6, 3])
                self.assertEqual(text.mask.sum().item(), 4)
                torch.testing.assert_close(boxes, torch.tensor([[0.5, 0.5, 0.5, 0.25]]))
                self.assertEqual(regions.sum().item(), args.imsize**2 // 8)

    def test_main_model_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            BertConfig().save_pretrained(tmp)
            for name, exp in EXPERIMENTS.items():
                args = preset(name)
                args.bert_model = tmp
                with torch.device("meta"):
                    model = build_model(args, pretrained=False)
                count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                self.assertEqual(count, exp.trainable_parameters)
                self.assertEqual(len(model.deepfuse.layers), 6)
                self.assertEqual(len(model.decoder.layers), 4)
                self.assertEqual(model.query_generator.t_queries.shape, (5, 256))
                self.assertEqual(
                    model.query_generator.proj_c_sem.in_features, (exp.imsize // 32) ** 2
                )
                self.assertFalse(any(p.requires_grad for p in model.rsam.parameters()))

    def test_query_text_padding(self):
        generator = TSPI(2, 5)
        scales = [torch.randn(1, channels, 3, 3) for channels in (128, 256, 512, 1024)]
        words = torch.randn(1, 4, 768)
        padding = torch.tensor([[False, False, True, True]])
        first = generator(scales, words, padding)
        words[:, 2:] = 5
        self.assertEqual(first.shape, (1, 5, 256))
        torch.testing.assert_close(first, generator(scales, words, padding))

    def test_decoder(self):
        decoder = TSD(256, depth=4, heads=8, points=4)
        q = torch.randn(1, 5, 256, requires_grad=True)
        visual = torch.randn(1, 9, 256)
        tokens = torch.randn(1, 3, 256)
        states = decoder(
            q,
            torch.zeros_like(q),
            visual,
            torch.zeros_like(visual),
            tokens,
            torch.zeros((1, 3), dtype=torch.bool),
        )
        self.assertEqual(states.shape, (4, 1, 5, 256))
        states[-1, 0, 0, 0].backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreater(q.grad.abs().sum().item(), 0)

    def test_box_and_region_supervision(self):
        boxes = torch.full((4, 1, 4), 0.45, requires_grad=True)
        masks = torch.zeros(4, 4, 1, 4, requires_grad=True)
        target = torch.full((1, 4), 0.5)
        regions = torch.zeros((1, 8, 8))
        regions[:, 2:6, 2:6] = 1
        losses = grounding_loss(boxes, target, masks, regions)
        self.assertEqual(set(losses), {"loss_giou", "loss_bbox", "BCEloss", "DICEloss"})
        self.assertAlmostEqual(losses["loss_bbox"].item(), 5.0, places=5)
        sum(losses.values()).backward()
        for grad in (boxes.grad, masks.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_reporting_threshold_and_clipping(self):
        predicted = xyxy2xywh(torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.5, 0.5]]))
        target = xyxy2xywh(torch.tensor([[0.0, 0.0, 1.0, 1.0], [-1.0, 0.0, 0.5, 0.5]]))
        report = summarize(batch_totals(predicted, target))
        self.assertEqual(report["hits"], 2)
        self.assertAlmostEqual(report["mIoU"], 75.0)
        self.assertAlmostEqual(report["cumIoU"], 60.0)
        self.assertEqual(summarize(batch_totals(predicted, target, selection=True))["hits"], 1)

    def test_distributed_accounting(self):
        args = preset("vrsbench")
        args.world_size = 3
        for pad in [False, True]:
            seen = []
            for rank in range(3):
                args.rank = rank
                seen.extend(make_loader(range(7), args, pad=pad).sampler)
            self.assertEqual(len(seen), 9 if pad else 7)
            self.assertEqual(sorted(set(seen)), list(range(7)))

    def test_checkpoint_loading(self):
        net = torch.nn.Linear(2, 3)
        weights = {"module." + k: v.clone() for k, v in net.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pth"
            save_snapshot({"args": preset("dior"), "model": weights}, path)
            ckpt = read_checkpoint(
                path, trusted=not hasattr(torch.serialization, "add_safe_globals")
            )
            load_model_state(net, ckpt, preset("dior"))
            with self.assertRaisesRegex(ValueError, "dataset"):
                load_model_state(net, ckpt, preset("opt"))
            del ckpt["model"]["module.bias"]
            with self.assertRaises(RuntimeError):
                load_model_state(net, ckpt, preset("dior"))


if __name__ == "__main__":
    unittest.main()
