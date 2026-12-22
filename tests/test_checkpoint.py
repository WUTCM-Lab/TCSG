"""Regression checks for full snapshots, tensor-only weights and legacy checkpoints."""

import pickle
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from configs import parse_args
from torch import nn
from utils.checkpoint import load_model_state, read_checkpoint


class UnexpectedMetadata:
    pass


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.args = parse_args(False, ["--dataset", "dior", "--checkpoint", "unused.pth"])

    def test_legacy_metadata_and_pure_state(self):
        net = nn.BatchNorm1d(2)
        snapshot = {
            "args": Namespace(dataset="RSVG_DIOR", imsize=800),
            "val_accu": np.float64(0.75),
            "model": {"module." + key: value for key, value in net.state_dict().items()},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.pth"
            torch.save(snapshot, path)
            loaded = read_checkpoint(
                path, trusted=not hasattr(torch.serialization, "add_safe_globals")
            )
            other = nn.BatchNorm1d(2)
            load_model_state(other, loaded, self.args)
            load_model_state(other, dict(net.state_dict()), self.args)
            loaded["dataset"] = "OPT_RSVG"
            with self.assertRaisesRegex(ValueError, "dataset"):
                load_model_state(other, loaded, self.args)

    def test_no_unrestricted_pickle_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.pth"
            torch.save({"args": UnexpectedMetadata()}, path)
            with self.assertRaises(pickle.UnpicklingError):
                read_checkpoint(path)

    def test_tensor_only_loading_needs_no_trust(self):
        net = nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            torch.save(dict(net.state_dict()), path)
            state = read_checkpoint(path)
            self.assertTrue(torch.equal(state["weight"], net.weight))
            self.assertEqual(set(state), {"weight", "bias"})

    def test_legacy_load_does_not_change_global_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pth"
            torch.save(
                {"model": nn.Linear(2, 3).state_dict(), "args": Namespace(dataset="DIOR_RSVG")},
                path,
            )
            if hasattr(torch.serialization, "get_safe_globals"):
                saved = list(torch.serialization.get_safe_globals())
                read_checkpoint(path)
                self.assertCountEqual(saved, list(torch.serialization.get_safe_globals()))
            else:
                with self.assertRaises(pickle.UnpicklingError):
                    read_checkpoint(path)
                self.assertEqual(read_checkpoint(path, trusted=True)["args"].dataset, "DIOR_RSVG")

    def test_reject_implicit_fixes(self):
        net = nn.BatchNorm1d(2)
        for key, replacement in (
            ("num_batches_tracked", None),
            ("weight", torch.ones(2, dtype=torch.float16)),
            ("weight", torch.ones(3)),
            ("unexpected", torch.ones(1)),
        ):
            with self.subTest(key=key):
                state = dict(net.state_dict())
                if replacement is None:
                    del state[key]
                else:
                    state[key] = replacement
                with self.assertRaisesRegex(RuntimeError, key):
                    load_model_state(net, state, self.args)

    def test_validate_legacy_bert_buffers(self):
        net = nn.Module()
        net.textmodel = nn.Module()
        net.textmodel.bert = nn.Module()
        net.textmodel.bert.embeddings = nn.Module()
        net.textmodel.bert.embeddings.position_embeddings = nn.Embedding(4, 2)
        state = dict(net.state_dict())
        key = "textmodel.bert.embeddings.position_ids"
        state[key] = torch.arange(4).view(1, 4)
        load_model_state(net, state, self.args)
        state[key][0, 2] = 0
        with self.assertRaisesRegex(ValueError, "position_ids"):
            load_model_state(net, state, self.args)
