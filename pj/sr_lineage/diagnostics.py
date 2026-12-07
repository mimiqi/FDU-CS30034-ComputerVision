"""Cheap, training-only branch activity diagnostics; not quality explanations."""
import math
import torch


class ModuleDiagnostics:
    def __init__(self, model):
        self.model = model

    def finish(self, step):
        groups = {'backbone': [], 'cab': [], 'oca': []}
        for name, value in self.model.named_parameters():
            role = 'cab' if '.conv_block.' in name else ('oca' if '.overlap_attn.' in name else 'backbone')
            if value.grad is not None:
                groups[role].append(value.grad.detach().double().square().sum())
        return [dict(step=step, component=name, gradient_l2=float(torch.stack(values).sum().sqrt()),
                     gradient_tensors=len(values)) for name,values in groups.items() if values]
