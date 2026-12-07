"""Observe module effects and gradients on scheduled real training batches."""
import torch


def rms(x):
    return float(x.detach().float().square().mean().sqrt())


class ModuleDiagnostics:
    def __init__(self, model):
        self.rows, self.handles, self.modules = [], [], {}
        for name, module in model.named_modules():
            if name.startswith('fusions.') and name.count('.') == 1:
                self.modules[name] = module
                self.handles.append(module.register_forward_hook(self.fusion(name)))
            elif name.endswith('.cca'):
                self.modules[name] = module
                self.handles.append(module.conv_du.register_forward_hook(self.attention(name)))

    def fusion(self, name):
        @torch.no_grad()
        def capture(module, args, result):
            x = args[0]
            gate_std = 0.
            if module.gate is not None:
                z = module.reduce(x)
                logits = module.gate(torch.cat((module.local(z), module.context(z)), dim=1))
                if module.mode == 'global':
                    logits = logits.mean(dim=(-2, -1), keepdim=True)
                gate_std = float(logits.softmax(dim=1)[:, :1].std(dim=(-2, -1), unbiased=False).mean())
            correction = result - x
            centered = correction - correction.mean(dim=(-2, -1), keepdim=True)
            self.rows.append(dict(layer=name, kind=module.mode, input_rms=rms(x),
                correction_ratio=rms(result - x) / max(rms(x), 1e-12),
                gate_spatial_std=gate_std, attention_spatial_std='',
                correction_centered_energy_fraction=(rms(centered) / max(rms(correction), 1e-12)) ** 2,
                project_bias_rms=rms(module.project.bias) if module.project.bias is not None else 0.))
        return capture

    def attention(self, name):
        @torch.no_grad()
        def capture(module, args, result):
            self.rows.append(dict(layer=name, kind='cca', input_rms='', correction_ratio='',
                gate_spatial_std='', attention_spatial_std=float(result.std(dim=(-2, -1), unbiased=False).mean())))
        return capture

    def finish(self, step):
        for handle in self.handles:
            handle.remove()
        rows = []
        for row in self.rows:
            module = self.modules[row['layer']]
            gradients = {}
            for component in ('reduce', 'local', 'context', 'gate', 'project', 'conv_du'):
                child = getattr(module, component, None)
                values = [p.grad.detach().float() for p in child.parameters() if p.grad is not None] if child is not None else []
                gradients['grad_' + component + '_rms'] = float(torch.sqrt(
                    sum(v.square().sum() for v in values) / sum(v.numel() for v in values))) if values else ''
            rows.append(dict(step=step, **row, **gradients))
        return rows
