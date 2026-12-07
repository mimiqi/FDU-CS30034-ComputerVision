"""Independent starts, active gradients and validation-only local selection."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

from sr.model import EDSR, parameter_count
from sr.utils import file_hash, write_json
from sr_refine.common import code_hash
from sr_refine.diagnostics import ModuleDiagnostics
from sr_refine.joint import resolve_selection
from sr_refine.models import LocalCCA, build, initialize


class JointInitialization(unittest.TestCase):
    def test_fusion_controls_share_tensors_and_have_immediate_gradients(self):
        cfg = dict(n_blocks=2, n_feats=16, bottleneck=8, fusion_after=[1, 2], scale=2,
                   fusion_initialization='scaled_random_projection', fusion_projection_scale=.1)
        torch.manual_seed(42)
        parent = dict(model=EDSR(cfg, 'base').state_dict())
        models = {v: initialize(cfg, v, parent, 100042) for v in ('base', 'mean', 'global', 'spatial')}
        x, target = torch.rand(2, 3, 17, 19), torch.rand(2, 3, 34, 38)
        predictions = {v: m(x) for v, m in models.items()}
        for variant in ('global', 'spatial'):
            torch.testing.assert_close(predictions['mean'], predictions[variant], rtol=0, atol=0)
        self.assertGreater(float((predictions['base'] - predictions['mean']).abs().max()), 0)
        self.assertEqual(parameter_count(models['global']), parameter_count(models['spatial']))
        for variant in ('mean', 'global', 'spatial'):
            model = models[variant]
            for key, value in parent['model'].items():
                torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
            observation = ModuleDiagnostics(model)
            torch.nn.functional.l1_loss(model(x), target).backward()
            for row in observation.finish(1):
                self.assertGreater(row['correction_ratio'], 0)
                for component in ('reduce', 'local', 'context', 'project') + (('gate',) if variant != 'mean' else ()):
                    self.assertGreater(row['grad_' + component + '_rms'], 0)

    def test_multiblock_cca_keeps_all_state_keys_and_parameter_count(self):
        cfg = dict(architecture='imdn', scale=2, n_feats=64)
        original = build(cfg, 'imdn')
        for indices in ([4, 5, 6], [1, 2, 3, 4, 5, 6]):
            converted = build(dict(cfg, cca_scope='local', cca_blocks=indices, cca_window=15), 'imdn')
            converted.load_state_dict(original.state_dict(), strict=True)
            self.assertEqual(set(converted.state_dict()), set(original.state_dict()))
            self.assertEqual(parameter_count(converted), parameter_count(original))
            self.assertEqual([i for i in range(1, 7) if isinstance(getattr(converted, f'IMDB{i}').cca, LocalCCA)], indices)


class Selection(unittest.TestCase):
    def test_selection_uses_validation_and_materializes_only_declared_local_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ('reports', 'status', 'configs', 'config_templates'):
                (root / folder).mkdir()
            manifest = root / 'manifest.json'
            samples = [dict(id=f'val{i}', split='val') for i in range(41)]
            write_json(manifest, dict(samples=samples))
            controls = [dict(name='screen_global', family='imdn_screen', splits=['val'])]
            controls += [dict(name=f'local{w}', family='imdn_screen', window=w, blocks=[1, 2, 3, 4, 5, 6], splits=['val']) for w in (15, 31)]
            template = dict(model=dict(architecture='imdn', scale=2), training=dict(seed=42))
            write_json(root / 'config_templates/imdn_local.json', template)
            plan = dict(source_sha256=code_hash(), manifest=str(manifest), manifest_sha256=file_hash(manifest),
                parents=dict(imdn=dict(sha256='official'), imdn_screen=dict(sha256='screen')),
                controls=controls, tasks=[dict(name='imdn_local', resolve_local_from_validation=True,
                    config_template_sha256=file_hash(root / 'config_templates/imdn_local.json'))])
            write_json(root / 'plan.json', plan)
            self.assertIsNone(resolve_selection(root))
            for control, score in zip(controls, (32., 32.1, 32.2)):
                folder = root / 'evaluations/val' / control['name']
                write_json(folder / 'summary.json', dict(split='val', source_sha256=code_hash(), checkpoint_sha256='screen',
                    psnr_rgb_db=score, ssim_rgb=.9))
                with (folder / 'per_image.csv').open('w') as handle:
                    writer = csv.DictWriter(handle, fieldnames=['id', 'psnr_rgb_db'])
                    writer.writeheader()
                    writer.writerows(dict(id=s['id'], psnr_rgb_db=score) for s in samples)
            write_json(root / 'evaluations/test/local15/summary.json', dict(psnr_rgb_db=999.))
            selection = resolve_selection(root)
            self.assertEqual(selection['selected']['window'], 31)
            self.assertFalse(selection['test_used_for_selection'])
            resolved = json.loads((root / 'configs/imdn_local.json').read_text())
            self.assertEqual(resolved['model']['cca_blocks'], [1, 2, 3, 4, 5, 6])
            self.assertEqual(resolved['model']['cca_window'], 31)
            self.assertEqual(resolve_selection(root), selection)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
