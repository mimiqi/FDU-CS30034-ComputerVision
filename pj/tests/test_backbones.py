"""Cross-architecture contracts for native padding and checkpoint identity."""
import tempfile
import unittest
from pathlib import Path

import torch

from sr.model import build_model, load_model, load_pretrained, parameter_count
from sr.utils import atomic_save


class BackboneContracts(unittest.TestCase):
    def test_pretrained_shapes_backprop_and_checkpoint_roundtrip(self):
        for variant, expected in (("imdn", 694404), ("swinir_light", 910152)):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                config = {"architecture": variant, "scale": 2}
                model = build_model(config, variant).eval()
                self.assertEqual(parameter_count(model), expected)
                value = torch.rand(1, 3, 9, 11)
                prediction = model(value)
                self.assertEqual(tuple(prediction.shape), (1, 3, 18, 22))
                prediction.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                path = Path(directory) / "checkpoint.pt"
                atomic_save({"format_version": 1, "variant": variant,
                             "config": {"model": config}, "model": model.state_dict()}, path)
                restored, _ = load_model(path, torch.device("cpu"))
                torch.testing.assert_close(model(value), restored(value))
                official = Path(directory) / "official.pth"
                atomic_save({"params": {"module." + k: v for k, v in model.state_dict().items()}}, official)
                imported = build_model(config, variant).eval()
                metadata = load_pretrained(imported, official)
                self.assertTrue(metadata["strict"])
                torch.testing.assert_close(model(value), imported(value))

    def test_mismatched_architecture_is_rejected(self):
        with self.assertRaises(ValueError):
            build_model({"architecture": "imdn", "scale": 2}, "swinir_light")


if __name__ == "__main__":
    unittest.main()
