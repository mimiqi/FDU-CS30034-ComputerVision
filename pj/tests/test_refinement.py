"""Numerical contracts and recovery checks for the two controlled extensions."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from sr.backbones.imdn_block import CCALayer
from sr.model import EDSR, build_model, parameter_count
from sr.prepare import assign_splits, scan_pairs
from sr.utils import atomic_save, file_hash, write_json
from sr_refine.common import code_hash, tree_hash
from sr_refine.models import LocalCCA, initialize, local_moments
from sr_refine.train import train


class LocalStatistics(unittest.TestCase):
    def test_local_moments_match_explicit_population_reference_and_borders(self):
        torch.manual_seed(1)
        for shape, window in (((2, 3, 9, 11), 5), ((1, 2, 4, 9), 7)):
            x = torch.randn(*shape, dtype=torch.float64) + 17
            mean, std = local_moments(x, window)
            kh, kw = min(window, shape[-2]), min(window, shape[-1])
            patches = x.unfold(2, kh, 1).unfold(3, kw, 1)
            reference_mean = patches.mean(dim=(-2, -1))
            reference_std = patches.var(dim=(-2, -1), unbiased=False).sqrt()
            padding = ((kw - 1) // 2, kw // 2, (kh - 1) // 2, kh // 2)
            torch.testing.assert_close(mean, F.pad(reference_mean, padding, mode='replicate'), atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(std, F.pad(reference_std, padding, mode='replicate'), atol=1e-12, rtol=1e-12)

    def test_whole_image_window_preserves_original_output_and_state(self):
        original = CCALayer(64)
        local = LocalCCA(original, 63)
        x = torch.randn(1, 64, 17, 19)
        torch.testing.assert_close(local(x), original(x), atol=0, rtol=0)
        self.assertEqual(set(original.state_dict()), set(local.state_dict()))
        self.assertEqual(parameter_count(original), parameter_count(local))

    def test_constant_and_varying_features_have_finite_gradients(self):
        for constant in (False, True):
            x = (torch.ones(1, 64, 9, 11) if constant else torch.randn(1, 64, 9, 11)).requires_grad_()
            layer = LocalCCA(CCALayer(64), 5)
            layer(x).square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters()))


class FusionInitialization(unittest.TestCase):
    def test_four_conditions_share_start_and_added_branch_tensors(self):
        cfg = dict(n_blocks=2, n_feats=8, bottleneck=4, fusion_after=[1, 2], scale=2)
        parent = {'model': EDSR(cfg, 'base').state_dict()}
        models = {variant: initialize(cfg, variant, parent) for variant in ('base', 'mean', 'global', 'spatial')}
        x = torch.rand(1, 3, 9, 11)
        reference = models['base'](x)
        for model in models.values():
            torch.testing.assert_close(model(x), reference, rtol=0, atol=0)
        for name, value in models['mean'].state_dict().items():
            torch.testing.assert_close(value, models['spatial'].state_dict()[name], rtol=0, atol=0)
        for name, value in models['global'].state_dict().items():
            torch.testing.assert_close(value, models['spatial'].state_dict()[name], rtol=0, atol=0)


class Recovery(unittest.TestCase):
    def test_resumed_continuations_match_uninterrupted_for_both_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(7)
            for split, names in (('Train', ('001', '002', '003')), ('Test', ('004',))):
                folder = root / 'data/Canon' / split / '2'
                folder.mkdir(parents=True)
                for name in names:
                    lr = rng.integers(0, 256, (17, 19, 3), dtype=np.uint8)
                    Image.fromarray(lr).save(folder / f'{name}_LR2.png')
                    Image.fromarray(lr.repeat(2, 0).repeat(2, 1)).save(folder / f'{name}_HR.png')
            manifest = root / 'manifest.json'
            write_json(manifest, dict(format_version=1, scale=2, data_root=str(root / 'data'),
                samples=assign_splits(scan_pairs(root / 'data'), .34, 42)))
            configs = [('edsr', 'spatial', dict(n_blocks=2, n_feats=8, bottleneck=4, fusion_after=[1, 2], scale=2,
                                                fusion_initialization='scaled_random_projection', fusion_projection_scale=.1)),
                       ('imdn', 'imdn', dict(architecture='imdn', scale=2, n_feats=16,
                                             cca_scope='local', cca_window=7, cca_blocks=[1, 3, 6]))]
            for family, variant, model_cfg in configs:
                with self.subTest(family=family):
                    parent_variant = 'base' if family == 'edsr' else 'imdn'
                    parent_cfg = {k: v for k, v in model_cfg.items() if not k.startswith('cca_')}
                    parent_path = root / (family + '_parent.pt')
                    source = Path(__file__).resolve().parents[1]
                    atomic_save(dict(format_version=1, model=build_model(parent_cfg, parent_variant).state_dict(),
                        source_sha256=tree_hash(source / 'sr'), manifest_sha256=file_hash(manifest)), parent_path)
                    cfg = dict(model=model_cfg, training=dict(seed=43, max_steps=4, patch_size=8,
                        batch_size=1, num_workers=0, cache_images=3, learning_rate=2e-5,
                        min_learning_rate=1e-6, log_every=1, validate_every=2),
                        evaluation=dict(border=0, data_range=1., ssim_win_size=11, ssim_sigma=1.5))
                    for kind in ('full', 'resumed'):
                        experiment = root / (family + kind)
                        write_json(experiment / 'configs/case.json', cfg)
                        write_json(experiment / 'plan.json', dict(source_sha256=code_hash(),
                            manifest=str(manifest), manifest_sha256=file_hash(manifest), data_root=str(root / 'data'),
                            module_seed=9153, tasks=[dict(name='case', family=family, variant=variant)],
                            parents={family: dict(path=str(parent_path), sha256=file_hash(parent_path),
                                source=str(source), source_sha256=tree_hash(source / 'sr'))}))
                        with contextlib.redirect_stdout(io.StringIO()):
                            if kind == 'resumed':
                                train(experiment, 'case', stop_after=2, device_name='cpu')
                            train(experiment, 'case', device_name='cpu')
                    states = [torch.load(root / (family + kind) / 'runs/case/checkpoints/last.pt', weights_only=True)
                              for kind in ('full', 'resumed')]
                    self.assertEqual(states[0]['best_step'], states[1]['best_step'])
                    for key, value in states[0]['model'].items():
                        torch.testing.assert_close(value, states[1]['model'][key], rtol=0, atol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
