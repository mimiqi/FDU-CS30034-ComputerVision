"""Intervention equivalence and disjoint region scoring contracts."""
import importlib.util
from pathlib import Path
import unittest

import torch

from sr.model import EDSR

path = Path(__file__).resolve().parents[1] / 'evaluation/gate_interventions.py'
spec = importlib.util.spec_from_file_location('gate_interventions', path)
interventions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interventions)


class GateInterventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.cfg = dict(scale=2, n_blocks=2, n_feats=8, bottleneck=4, fusion_after=[1, 2])
        self.model = EDSR(self.cfg, 'spatial').eval()
        self.input = torch.rand(1, 3, 17, 19)

    def test_native_is_exact_and_parameters_unchanged(self):
        before = interventions.state_hash(self.model)
        expected = self.model(self.input)
        for mode in ['uniform', 'global', 'native']:
            interventions.install_intervention(self.model, mode)
            output = self.model(self.input)
        self.assertTrue(torch.equal(expected, output))
        self.assertEqual(before, interventions.state_hash(self.model))

    def test_global_matches_frozen_global_architecture(self):
        expected = EDSR(self.cfg, 'global').eval()
        expected.load_state_dict(self.model.state_dict(), strict=True)
        interventions.install_intervention(self.model, 'global')
        self.assertTrue(torch.equal(expected(self.input), self.model(self.input)))

    def test_uniform_matches_average_and_ignores_gate_weights(self):
        expected = EDSR(self.cfg, 'mean').eval()
        expected.load_state_dict({k: v for k, v in self.model.state_dict().items() if '.gate.' not in k}, strict=True)
        interventions.install_intervention(self.model, 'uniform')
        self.assertTrue(torch.equal(expected(self.input), self.model(self.input)))
        with torch.no_grad():
            for fusion in self.model.fusions.values():
                fusion.gate.weight.fill_(100)
        self.assertTrue(torch.equal(expected(self.input), self.model(self.input)))

    def test_zero_logits_make_all_modes_identical(self):
        with torch.no_grad():
            for fusion in self.model.fusions.values():
                fusion.gate.weight.zero_(); fusion.gate.bias.zero_()
        outputs = []
        for mode in interventions.MODES:
            interventions.install_intervention(self.model, mode)
            outputs.append(self.model(self.input))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.equal(outputs[0], outputs[2]))

    def test_regions_cover_all_pixels_and_identify_a_straight_edge(self):
        hr = torch.zeros(3, 96, 96)
        hr[:, :, 48:] = 1
        labels = interventions.region_labels(hr)
        self.assertEqual(labels.dtype, torch.uint8)
        self.assertTrue(set(labels.unique().tolist()).issubset({0, 1, 2}))
        self.assertGreater(int((labels == 0).sum()), 0)
        self.assertGreater(int((labels == 1).sum()), 0)
        scored = interventions.region_scores(hr * .9, hr, labels)
        self.assertEqual(sum(r['pixels'] for r in scored), 96 * 96)
        self.assertAlmostEqual(sum(r['sse_rgb_mean'] for r in scored) / (96 * 96),
                               float(((hr.double() * .9 - hr.double()) ** 2).mean()), places=8)

    def test_constant_reference_is_all_flat_and_empty_regions_are_explicit(self):
        hr = torch.full((3, 32, 32), .5)
        labels = interventions.region_labels(hr)
        self.assertTrue(torch.equal(labels, torch.zeros_like(labels)))
        values = interventions.region_scores(hr, hr, labels)
        self.assertEqual(values[0]['psnr_rgb_db'], 'Infinity')
        self.assertEqual(values[1]['pixels'], 0)
        self.assertIsNone(values[1]['mse_rgb'])


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
