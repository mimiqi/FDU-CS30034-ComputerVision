"""Exercise initialization, step-zero selection, resume and RGB evaluation together."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from sr import evaluate, train
from sr.model import build_model
from sr.prepare import assign_splits, scan_pairs
from sr.utils import atomic_save, write_json


class TrainingFlow(unittest.TestCase):
    def test_resume_matches_uninterrupted_for_both_backbones(self):
        for variant in ("imdn", "swinir_light"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                rng = np.random.default_rng(7)
                for split, names in (("Train", ("001", "002", "003")), ("Test", ("004",))):
                    folder = root / "data" / "Canon" / split / "2"
                    folder.mkdir(parents=True)
                    for name in names:
                        lr = rng.integers(0, 256, (17, 19, 3), dtype=np.uint8)
                        Image.fromarray(lr).save(folder / f"{name}_LR2.png")
                        Image.fromarray(lr.repeat(2, 0).repeat(2, 1)).save(folder / f"{name}_HR.png")
                manifest = root / "manifest.json"
                write_json(manifest, {"format_version": 1, "scale": 2,
                                      "data_root": str(root / "data"),
                                      "samples": assign_splits(scan_pairs(root / "data"), .34, 42)})
                cfg = {"model": {"architecture": variant, "scale": 2},
                       "training": {"seed": 42, "patch_size": 8, "batch_size": 1,
                                    "max_steps": 4, "learning_rate": 1e-4,
                                    "min_learning_rate": 1e-6, "validate_every": 2,
                                    "log_every": 1, "num_workers": 0,
                                    "cache_images": 3, "validate_initial": True},
                       "evaluation": {"border": 0, "data_range": 1.0,
                                      "ssim_win_size": 11, "ssim_sigma": 1.5}}
                config = root / "config.json"
                write_json(config, cfg)
                pretrained = root / "official.pth"
                atomic_save(build_model(cfg["model"], variant).state_dict(), pretrained)
                common = ["train", "--config", str(config), "--manifest", str(manifest),
                          "--variant", variant, "--device", "cpu"]
                interrupted, full = root / "interrupted", root / "full"
                with contextlib.redirect_stdout(io.StringIO()):
                    with patch.object(sys, "argv", common + ["--run-dir", str(interrupted),
                                      "--pretrained", str(pretrained), "--stop-after", "2"]):
                        train.main()
                    with patch.object(sys, "argv", common + ["--run-dir", str(interrupted), "--resume"]):
                        train.main()
                    with patch.object(sys, "argv", common + ["--run-dir", str(full), "--pretrained", str(pretrained)]):
                        train.main()
                a = torch.load(interrupted / "checkpoints/last.pt", weights_only=True)
                b = torch.load(full / "checkpoints/last.pt", weights_only=True)
                self.assertEqual(a["step"], 4)
                self.assertEqual(a["best_step"], b["best_step"])
                for key in a["model"]:
                    torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
                self.assertEqual((interrupted / "validation.csv").read_text().count("\n"), 4)
                self.assertTrue((interrupted / "checkpoints/initial.pt").is_file())
                output = root / "evaluation"
                with contextlib.redirect_stdout(io.StringIO()), patch.object(sys, "argv", [
                    "evaluate", "--manifest", str(manifest), "--checkpoint",
                    str(interrupted / "checkpoints/best.pt"), "--output", str(output),
                    "--device", "cpu", "--warmup", "0", "--repeats", "1", "--save-images"]):
                    evaluate.main()
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(summary["method"], variant)
                self.assertEqual(summary["image_count"], 1)
                self.assertTrue(summary["initialization"]["strict"])


if __name__ == "__main__":
    unittest.main()
