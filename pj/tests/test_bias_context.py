"""Bias and dilation interventions retain paired initialization and gradients."""
import unittest
import torch
from sr.model import EDSR, parameter_count
from sr_refine.models import build, initialize
from sr_refine.diagnostics import ModuleDiagnostics


class BiasContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.cfg = dict(scale=2, n_blocks=2, n_feats=8, bottleneck=4, fusion_after=[1, 2],
                        fusion_initialization='scaled_random_projection', fusion_projection_scale=.1)
        self.parent = dict(model=EDSR(self.cfg, 'base').state_dict())
        self.x = torch.rand(2, 3, 17, 19)

    def test_default_is_exactly_original(self):
        torch.manual_seed(9); expected = EDSR(self.cfg, 'spatial')
        torch.manual_seed(9); actual = build(self.cfg, 'spatial')
        self.assertTrue(torch.equal(expected(self.x), actual(self.x)))

    def test_no_bias_removes_only_projection_biases(self):
        original = build(self.cfg, 'spatial')
        model = build(dict(self.cfg, fusion_project_bias=False), 'spatial')
        self.assertEqual(parameter_count(original) - parameter_count(model), 16)
        self.assertTrue(all(m.project.bias is None for m in model.fusions.values()))
        self.assertTrue(all(m.gate.bias is not None for m in model.fusions.values()))

    def test_dilation_changes_sampling_but_not_parameter_count(self):
        narrow = build(dict(self.cfg, fusion_project_bias=False), 'spatial')
        wide = build(dict(self.cfg, fusion_project_bias=False, fusion_context_dilation=2), 'spatial')
        self.assertEqual(parameter_count(narrow), parameter_count(wide))
        self.assertTrue(all(m.context[0].dilation == (2, 2) and m.context[0].padding == (4, 4) for m in wide.fusions.values()))
        self.assertEqual(wide(self.x).shape, (2, 3, 34, 38))

    def test_shared_initial_predictions_and_real_branch_gradients(self):
        cfg = dict(self.cfg, fusion_project_bias=False, fusion_context_dilation=2)
        models = [initialize(cfg, v, self.parent, 100071) for v in ['mean', 'global', 'spatial']]
        outputs = [m(self.x) for m in models]
        self.assertTrue(torch.equal(outputs[0], outputs[1]) and torch.equal(outputs[1], outputs[2]))
        for model in models:
            diagnostics = ModuleDiagnostics(model)
            model(self.x).square().mean().backward()
            rows = diagnostics.finish(1)
            for row in rows:
                self.assertEqual(row['project_bias_rms'], 0.)
                self.assertGreater(row['correction_centered_energy_fraction'], 0)
                for component in ['reduce', 'local', 'context', 'project']:
                    self.assertGreater(row['grad_' + component + '_rms'], 0)
                if row['kind'] != 'mean': self.assertGreater(row['grad_gate_rms'], 0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
