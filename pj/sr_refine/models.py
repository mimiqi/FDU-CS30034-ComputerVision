"""Multi-scale fusion and TLC-inspired local mean/std CCA conversion.

The CCA conversion is a custom adaptation, not the upstream TLC implementation.
Learned 1x1 transforms and all state-dict keys are retained. Valid local windows
are replicated at borders; descriptors use population variance and a 1e-12
variance floor for finite gradients. A window covering the whole input executes
the original CCA exactly. Only IMDB6 is converted in this first experiment.
"""
import torch
from torch import nn
from torch.nn import functional as F

from sr.model import EDSR, build_model
from sr.backbones.imdn_block import stdv_channels


def local_moments(x, window):
    if not isinstance(window, int) or window < 3 or window % 2 != 1:
        raise ValueError('Local window must be an odd integer >= 3')
    kh, kw = min(window, x.shape[-2]), min(window, x.shape[-1])
    # Centering improves E[x^2]-E[x]^2 accuracy without changing the moments.
    # Separable pooling avoids quadratic window cost and cumsum CUDA nondeterminism.
    center = x.mean(dim=(-2, -1), keepdim=True).detach()
    delta = x - center

    def pool(value):
        value = F.avg_pool2d(value, (1, kw), stride=1)
        return F.avg_pool2d(value, (kh, 1), stride=1)

    mean_delta = pool(delta)
    variance = (pool(delta.square()) - mean_delta.square()).clamp_min(1e-12)
    padding = ((kw - 1) // 2, kw // 2, (kh - 1) // 2, kh // 2)
    mean = F.pad(mean_delta + center, padding, mode='replicate')
    std = F.pad(variance.sqrt(), padding, mode='replicate')
    return mean, std


class LocalCCA(nn.Module):
    def __init__(self, original, window):
        super().__init__()
        if not isinstance(window, int) or window < 3 or window % 2 != 1:
            raise ValueError('Local window must be an odd integer >= 3')
        self.window = window
        self.conv_du = original.conv_du
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        if self.window >= max(x.shape[-2:]):
            descriptor = stdv_channels(x) + self.avg_pool(x)
        else:
            mean, std = local_moments(x, self.window)
            descriptor = mean + std
        return x * self.conv_du(descriptor)


def build(config, variant):
    model = build_model(config, variant)
    if variant in ('base', 'mean', 'global', 'spatial'):
        dilation = config.get('fusion_context_dilation', 1)
        bias = config.get('fusion_project_bias', True)
        if type(dilation) is not int or dilation < 1 or type(bias) is not bool:
            raise ValueError('Fusion dilation must be a positive integer and project bias a bool')
        for fusion in model.fusions.values():
            fusion.context[0].dilation = (dilation, dilation)
            fusion.context[0].padding = (2 * dilation, 2 * dilation)
            if not bias:
                fusion.project.bias = None
    if variant == 'imdn' and config.get('cca_scope', 'global') == 'local':
        blocks = config.get('cca_blocks', [6])
        if not blocks or len(set(blocks)) != len(blocks) or any(i not in range(1, 7) for i in blocks):
            raise ValueError('cca_blocks must contain unique IMDB indices from1 to6')
        for index in blocks:
            block = getattr(model, f'IMDB{index}')
            block.cca = LocalCCA(block.cca, config['cca_window'])
    return model


def initialize(config, variant, parent, module_seed=9153):
    """Identical shared and branch weights across mean/global/spatial controls."""
    torch.manual_seed(module_seed)
    model = build(config, variant)
    missing, unexpected = model.load_state_dict(parent['model'], strict=False)
    expected = {name for name in model.state_dict() if name.startswith('fusions.')}
    if set(missing) != expected or unexpected:
        raise ValueError('Parent must supply exactly the shared backbone weights')
    if variant in ('mean', 'global', 'spatial'):
        # A common template prevents constructor order/gate parameters from changing
        # the second branch initialization in the fixed-average control.
        torch.manual_seed(module_seed)
        template = EDSR(config, 'spatial')
        common = {name: tensor for name, tensor in template.state_dict().items()
                  if name.startswith('fusions.') and name in model.state_dict()}
        model.load_state_dict({**model.state_dict(), **common}, strict=True)
        for fusion in model.fusions.values():
            policy = config.get('fusion_initialization', 'zero_projection')
            if policy == 'scaled_random_projection':
                scale = config.get('fusion_projection_scale', .1)
                if not 0 < scale <= 1:
                    raise ValueError('fusion_projection_scale must be in(0,1]')
                with torch.no_grad():
                    fusion.project.weight.mul_(scale)
                if fusion.gate is not None:
                    nn.init.zeros_(fusion.gate.weight)
                    nn.init.zeros_(fusion.gate.bias)
            elif policy == 'zero_projection':
                nn.init.zeros_(fusion.project.weight)
            else:
                raise ValueError('Unknown fusion initialization policy')
            if fusion.project.bias is not None:
                nn.init.zeros_(fusion.project.bias)
    return model
