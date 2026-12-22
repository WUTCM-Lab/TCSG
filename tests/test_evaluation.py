"""Check serial replay of distributed evaluation without dataset downloads."""

import unittest

import torch
from configs import parse_args
from eval import benchmark_report, collect_boxes


class Echo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, images, texts):
        self.batches.append(texts.tensors.flatten().tolist())
        return images.tensors


class TestEvaluation(unittest.TestCase):
    def test_uneven_shards(self):
        records = []
        for i in range(7):
            gt = torch.tensor([0.5, 0.5, 0.3, 0.3])
            pred = gt.clone()
            if i == 0:
                pred[0] = 0.0
            records.append(
                (pred, torch.zeros(1), torch.tensor([i]), torch.ones(1), gt, torch.ones(1))
            )
        args = parse_args(
            False,
            [
                "--dataset",
                "vrsbench",
                "--device",
                "cpu",
                "--checkpoint",
                "unused",
                "--workers",
                "0",
                "--batch-size",
                "2",
            ],
        )
        args.rank, args.world_size = 0, 1
        normal = collect_boxes(Echo(), records, args, torch.device("cpu"))
        model = Echo()
        args.match_log_sampling = True
        pred, targets = collect_boxes(model, records, args, torch.device("cpu"))
        self.assertEqual(model.batches, [[0, 3], [6], [1, 4], [0], [2, 5], [1]])
        self.assertTrue(torch.equal(pred[:7], normal[0]))
        self.assertTrue(torch.equal(pred[-2:], normal[0][:2]))
        result = benchmark_report(pred, targets, len(records))
        self.assertEqual((result["samples"], result["padding"], result["hits"]), (9, 2, 7))
        self.assertEqual(result["unique"], benchmark_report(*normal, 7)["unique"])
        self.assertEqual(result["unique"]["hits"], 6)

    def test_count_and_digest(self):
        gt = torch.tensor([[0.5, 0.5, 1.0, 1.0]])
        whole = benchmark_report(gt, gt, 1)
        moved = benchmark_report(gt * 0.99, gt, 1)
        self.assertNotEqual(whole["prediction_sha256"], moved["prediction_sha256"])
        self.assertEqual(whole["target_sha256"], moved["target_sha256"])
        self.assertEqual(whole["padding"], 0)
        self.assertEqual(whole["unique"]["Pr@0.5"], 100)


if __name__ == "__main__":
    unittest.main()
