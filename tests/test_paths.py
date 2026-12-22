"""Check inference dataset discovery using only temporary files."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from datasets import build_dataset
from datasets.paths import resolve_annotation, resolve_images
from PIL import Image


class TestPaths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(
            dataset="DIOR_RSVG",
            split_root=self.root / "data",
            image_root=self.root,
            image_dir=None,
            annotation=None,
            imsize=800,
            max_query_len=20,
            bert_model=self.root,
        )
        (self.root / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nroof\n")

    def file(self, relative):
        path = self.root / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
        return path

    def images(self, *filenames, split="test"):
        records = [(file, [0, 0, 1, 1], "roof") for file in filenames]
        return resolve_images(self.args, split, records, "annotations.pth")

    def test_aliases_preserve_model_id_and_expressions(self):
        path = self.file("data/RSVG_DIOR/DIOR_RSVG_test.pth")
        row = ("tile.png", [1, 1, 3, 3], "Roof.")
        torch.save([row, row], path)
        image = self.file("RSVG_DIOR/tile.png")
        Image.new("RGB", (4, 4)).save(image)
        ds = build_dataset("test", self.args)
        self.assertEqual(ds.annotation_path, path)
        self.assertEqual(self.args.dataset, "DIOR_RSVG")
        self.assertEqual(ds.records, [row, row])
        self.assertEqual(ds.image_paths, [image, image])
        torch.testing.assert_close(ds[1][4], torch.full((4,), 0.5))

    def test_independent_annotation_aliases(self):
        for layout in ["DIOR_RSVG/RSVG_DIOR_test.pth", "RSVG_DIOR/test.pth", "RSVG_DIOR_test.pth"]:
            path = self.file("data/" + layout)
            self.assertEqual(resolve_annotation(self.args, "test"), path)
            path.unlink()
        self.args.dataset = "OPT_RSVG"
        path = self.file("data/RSVG_OPT/RSVG_OPT_test.pth")
        self.assertEqual(resolve_annotation(self.args, "test"), path)
        image = self.file("RSVG_OPT/Image/1.png")
        self.assertEqual(self.images("1.png")[1], [image])

    def test_vrs_image_prefixes(self):
        self.args.dataset = "VRSBench_Ref"
        for split in ("train", "val"):
            image = self.file(f"VRSBench_Ref/Images_{split}/1.png")
            for relative in (
                "1.png",
                f"Images_{split}/1.png",
                f"VRSBench_Ref/Images_{split}/1.png",
            ):
                self.assertEqual(self.images(relative, split=split)[1], [image])
        image = self.file("VRSBench_Ref/2.png")
        self.assertEqual(self.images("2.png", split="val")[1], [image])

    def test_ambiguity_and_explicit_selection(self):
        first = self.file("data/DIOR_RSVG/DIOR_RSVG_test.pth")
        self.file("data/RSVG_DIOR/RSVG_DIOR_test.pth")
        with self.assertRaisesRegex(ValueError, "--annotation"):
            resolve_annotation(self.args, "test")
        self.args.annotation = str(first)
        self.assertEqual(resolve_annotation(self.args, "test"), first)
        image = self.file("DIOR_RSVG/JPEGImages/first.png")
        self.file("RSVG_DIOR/first.png")
        with self.assertRaisesRegex(ValueError, "--image-dir"):
            self.images("first.png")
        self.file("DIOR_RSVG/JPEGImages/second.png")
        self.assertEqual(self.images("first.png", "second.png")[0], image.parent)
        self.args.image_dir = str(image.parent)
        self.assertEqual(self.images("first.png")[1], [image])
        with self.assertRaisesRegex(FileNotFoundError, "missing.png"):
            self.images("first.png", "missing.png")

    def test_wrong_split_and_unsafe_paths(self):
        other = self.file("data/RSVG_DIOR/RSVG_DIOR_val.pth")
        with self.assertRaises(FileNotFoundError):
            resolve_annotation(self.args, "test")
        self.args.annotation = str(other)
        with self.assertRaisesRegex(ValueError, "test"):
            resolve_annotation(self.args, "test")
        self.args.annotation = str(self.file("data/OPT_RSVG_test.pth"))
        with self.assertRaisesRegex(ValueError, "DIOR_RSVG"):
            resolve_annotation(self.args, "test")
        self.args.image_dir = str(self.root / "Images_train")
        with self.assertRaisesRegex(ValueError, "val"):
            self.images("a.png", split="val")
        self.args.image_dir = None
        for name in ("../a.png", "/a.png", r"C:\a.png", r"..\a.png", "", "Images_train/a.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.images(name, split="val")
        link = self.root / "DIOR_RSVG" / "outside.png"
        link.parent.mkdir()
        link.symlink_to(self.file("outside.png"))
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.images("outside.png")


if __name__ == "__main__":
    unittest.main()
