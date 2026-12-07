"""Verify padding, recomputation and official EMA checkpoint contracts."""
import copy
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from sr.backbones.hat import HAT
from sr.backbones.large import HATx2
from sr.model import build_model, load_pretrained


class LargeBackboneTests(unittest.TestCase):
    @staticmethod
    def hat_config():
        return dict(upscale=2, in_chans=3, img_size=8, window_size=4, embed_dim=12,
                    depths=[2], num_heads=[3], compress_ratio=3, squeeze_factor=3,
                    overlap_ratio=0.5, mlp_ratio=2, upsampler='pixelshuffle',
                    resi_connection='1conv', drop_path_rate=0.1)

    def test_hat_wrapper_matches_explicit_upstream_padding(self):
        torch.manual_seed(4)
        reference = HAT(**self.hat_config()).eval()
        model = HATx2(**self.hat_config(), attention_window_batch_size=2).eval()
        model.load_state_dict(reference.state_dict(), strict=True)
        x = torch.rand(1, 3, 17, 19)
        with torch.no_grad():
            expected = reference(F.pad(x, (0, 1, 0, 3), mode='reflect'))[..., :34, :38]
            actual = model(x)
        self.assertEqual(actual.shape, (1, 3, 34, 38))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_hat_recomputation_preserves_output_and_gradients(self):
        torch.manual_seed(8)
        model = HATx2(**self.hat_config(), activation_checkpoint=False).train()
        recomputed = copy.deepcopy(model)
        recomputed.activation_checkpoint = True
        x = torch.rand(2, 3, 8, 8)
        torch.manual_seed(91)
        reference = model(x)
        reference.square().mean().backward()
        torch.manual_seed(91)
        actual = recomputed(x)
        actual.square().mean().backward()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        for (name, a), (_, b) in zip(model.named_parameters(), recomputed.named_parameters()):
            if a.grad is None:
                self.assertIsNone(b.grad, name)
            else:
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7, msg=name)

    def test_atdv2_native_padding_and_backward(self):
        config = dict(architecture='atd_v2', scale=2, network=dict(
            upscale=2, in_chans=3, img_size=8, window_size=4, embed_dim=12,
            depths=[2], num_heads=[3], dim_ffn_td=4, category_size=16,
            num_tokens=8, reducted_dim=4, convffn_kernel_size=3, mlp_ratio=2,
            upsampler='pixelshuffle', resi_connection='1conv', use_checkpoint=True))
        model = build_model(config, 'atd_v2')
        with torch.no_grad():
            result = model.eval()(torch.rand(1, 3, 17, 19))
        self.assertEqual(result.shape, (1, 3, 34, 38))
        model.train()(torch.rand(1, 3, 8, 8)).square().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_official_ema_is_loaded_strictly(self):
        model = HATx2(**self.hat_config())
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pth'
            torch.save({'params_ema': state}, path)
            self.assertEqual(load_pretrained(model, path)['state_key'], 'params_ema')
            state.pop(next(iter(state)))
            torch.save({'params_ema': state}, path)
            with self.assertRaises(RuntimeError):
                load_pretrained(model, path)


if __name__ == '__main__':
    unittest.main()
