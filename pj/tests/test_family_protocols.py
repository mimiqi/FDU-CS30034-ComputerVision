"""Check scale-transfer boundaries and sampling reproducibility on CPU."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from families.runtime import evaluate, state_dict_from, transfer_x4_to_native_x2
from families.train import learning_rate


class TransferTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(35, 160, 3))])
        self.feature_extractor = nn.Sequential(nn.Conv2d(3, 32, 3))


class FamilyProtocols(unittest.TestCase):
    def test_only_documented_scale_transfer_is_allowed(self):
        target = TransferTarget()
        state = {k: torch.randn_like(v) for k, v in target.state_dict().items() if not k.startswith('feature_extractor.')}
        state['input_blocks.0.0.weight'] = torch.randn(160, 6, 3, 3)
        original = state['input_blocks.0.0.weight'].clone()
        transfer_x4_to_native_x2(target, state)
        torch.testing.assert_close(target.input_blocks[0][0].weight[:, :3], original[:, :3], rtol=0, atol=0)
        self.assertEqual(target.input_blocks[0][0].weight[:, 3:].count_nonzero(), 0)
        with self.assertRaises(AssertionError):
            transfer_x4_to_native_x2(target, {**state, 'unexpected.weight': torch.zeros(1)})

    def test_ema_selection_and_compilation_prefixes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.pt'
            torch.save({'params': {'weight': torch.zeros(1)},
                        'params_ema': {'module._orig_mod.weight': torch.ones(1)}}, path)
            state, metadata = state_dict_from(path)
            self.assertEqual(state['weight'].item(), 1)
            self.assertEqual(metadata['removed_prefixes'], ['module.', '_orig_mod.'])
            self.assertEqual(metadata['state_key'], 'params_ema')

    def test_sampling_is_independent_of_order_and_preserves_rng(self):
        class Samples:
            def __init__(self, order):
                self.order = order
                self.samples = [dict(camera='canon') for _ in order]

            def __len__(self):
                return len(self.order)

            def __getitem__(self, index):
                number = self.order[index]
                lr = torch.rand(3, 12, 13, generator=torch.Generator().manual_seed(number))
                return lr, F.interpolate(lr[None], scale_factor=2, mode='nearest')[0], str(number)

        class RandomModel(nn.Module):
            def forward(self, lr):
                sr = F.interpolate(lr, scale_factor=2, mode='nearest')
                return sr + torch.randn_like(sr) * .01

        config = {'evaluation': dict(border=0, data_range=1., ssim_win_size=11, ssim_sigma=1.5)}
        before = torch.get_rng_state()
        first, _ = evaluate(RandomModel(), Samples([1, 2]), torch.device('cpu'), config, seed=7)
        second, _ = evaluate(RandomModel(), Samples([2, 1]), torch.device('cpu'), config, seed=7)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        scores = lambda data: {r['id']: (r['psnr_rgb_db'], r['ssim_rgb']) for r in data}
        self.assertEqual(scores(first), scores(second))

    def test_warmup_and_cosine_endpoints(self):
        training = dict(warmup_steps=500, max_steps=20000, learning_rate=5e-5, min_learning_rate=1e-6)
        self.assertAlmostEqual(learning_rate(training, 500), 5e-5)
        self.assertAlmostEqual(learning_rate(training, 20000), 1e-6)
        self.assertLess(learning_rate(training, 1), learning_rate(training, 500))


if __name__ == '__main__':
    unittest.main()
