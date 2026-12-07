"""Check repeated scores survive publication and seed0 figures use matching records."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

PJ = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('family_publisher', PJ / 'evaluation/publish_family_backbones.py')
REPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORTER)


class FamilyReporting(unittest.TestCase):
    def test_sampling_scores_and_canonical_figures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            exp, output = root / 'experiment', root / 'report'
            run = exp / 'runs/mambairv2'
            run.mkdir(parents=True)
            config = dict(training=dict(max_steps=20000, learning_rate=1e-4, patch_size=64, batch_size=8))
            for name, value in [('config', config), ('environment', {}), ('initialization', {})]:
                (run / (name + '.json')).write_text(json.dumps(value))
            (run / 'train.csv').write_text('step,loss,l1\n100,0.1,0.1\n20000,0.01,0.01\n')
            (run / 'validation.csv').write_text('step,psnr_rgb_db\n0,29\n20000,32\n')
            for directory, name in [('probes', 'mambairv2'), ('status', 'mambairv2_execution')]:
                (exp / directory).mkdir()
                (exp / directory / (name + '.json')).write_text('{}')
            measured = {}
            for split in ('val', 'test'):
                for label in ('finetuned', 'initial'):
                    for seed in (0, 1, 2):
                        folder = exp / 'evaluations' / split / ('mambairv2_' + label) / ('seed' + str(seed))
                        folder.mkdir(parents=True)
                        summary = dict(status='measured', method='mambairv2', split=split, config=config,
                            image_count=1, parameters=22903001, total_parameters=22903001,
                            checkpoint_step=20000 if label == 'finetuned' else 0, manifest_sha256='fixture',
                            protocol={}, initialization=dict(type='official_x2_pretrained', path='fixture.pth'),
                            psnr_rgb_db=30.+seed, ssim_rgb=.9, lpips_alex=.1, forward_ms=1., sampling_seed=seed)
                        scores = [dict(id=split + '/sample', camera='Canon', psnr_rgb_db=30.+seed,
                                       ssim_rgb=.9, lpips_alex=.1, forward_ms=1.)]
                        (folder / 'summary.json').write_text(json.dumps(summary))
                        REPORTER.table(folder / 'per_image.csv', scores)
                        if seed == 0 and label == 'finetuned':
                            image = folder / 'images' / (split + '/sample.png')
                            image.parent.mkdir(parents=True)
                            Image.new('RGB', (32, 32), 'gray').save(image)
                        measured[(split, label, seed)] = (summary, scores)
            with patch.multiple(REPORTER, EXP=exp, OUTPUT=output):
                statistics = REPORTER.publish('mambairv2', measured)
                self.assertEqual(len(statistics), 4)
                self.assertEqual(statistics[0]['psnr_rgb_db_mean'], 31.)
                self.assertEqual(statistics[0]['psnr_rgb_db_sample_sd'], 1.)
                self.assertEqual(statistics[1]['adaptation_steps'], 0)
                for seed in (0, 1, 2):
                    raw = output / 'mambairv2/raw/test_finetuned' / ('seed' + str(seed))
                    self.assertEqual(json.loads((raw / 'summary.json').read_text())['sampling_seed'], seed)
                with patch.object(REPORTER.subprocess, 'run') as render:
                    REPORTER.panels(['mambairv2'], dict(manifest='fixture.json'))
                    self.assertEqual(render.call_count, 2)
                canonical = output / 'panels_mambairv2/canonical_inputs/test/mambairv2'
                self.assertEqual(json.loads((canonical / 'summary.json').read_text())['psnr_rgb_db'], 30.)
                self.assertEqual((canonical / 'images/test/sample.png').resolve(),
                    (exp / 'evaluations/test/mambairv2_finetuned/seed0/images/test/sample.png').resolve())
                self.assertTrue((output / 'mambairv2/training_curves.png').is_file())


if __name__ == '__main__':
    unittest.main()
