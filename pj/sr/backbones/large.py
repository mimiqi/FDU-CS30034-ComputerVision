"""Input and memory adapters for the pinned, full-size x2 models."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .hat import HAT, OCAB


class HATx2(HAT):
    """Apply official HATModel-style reflect padding and optional recomputation.

    The upstream HAT architecture expects dimensions divisible by its window;
    the original BasicSR model supplies padding outside the architecture.
    Recomputing each RHAG during backward preserves parameters and forward
    semantics, and avoids retaining every group's activations on an A40.
    At inference, independent OCAB windows are processed in batches. Feature
    maps and channel statistics still use the complete image.
    """
    def __init__(self, *, activation_checkpoint=False, attention_window_batch_size=64, **kwargs):
        super().__init__(**kwargs)
        self.activation_checkpoint = activation_checkpoint
        if not isinstance(attention_window_batch_size, int) or attention_window_batch_size < 0:
            raise ValueError('Attention window batch size must be a nonnegative integer')
        for module in self.modules():
            if isinstance(module, OCAB):
                module.attention_window_batch_size = attention_window_batch_size

    def forward_features(self, x):
        if not (self.activation_checkpoint and self.training and torch.is_grad_enabled()):
            return super().forward_features(x)
        x_size = (x.shape[2], x.shape[3])
        params = {
            'attn_mask': self.calculate_mask(x_size).to(x.device),
            'rpi_sa': self.relative_position_index_SA,
            'rpi_oca': self.relative_position_index_OCA,
        }
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for layer in self.layers:
            x = checkpoint(layer, x, x_size, params, use_reentrant=False,
                           preserve_rng_state=True)
        return self.patch_unembed(self.norm(x), x_size)

    def forward(self, x):
        height, width = x.shape[-2:]
        pad_h, pad_w = (-height) % self.window_size, (-width) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        result = super().forward(x)
        return result[..., :height * self.upscale, :width * self.upscale]


def build_large(config, variant):
    network = dict(config['network'])
    if network.get('upscale') != 2 or network.get('in_chans') != 3:
        raise ValueError('Large backbones require RGB x2 configurations')
    if variant == 'hat_l':
        return HATx2(activation_checkpoint=config.get('activation_checkpoint', False),
                     attention_window_batch_size=config.get('attention_window_batch_size', 64), **network)
    if variant == 'atd_v2':
        from .atd import ATD
        return ATD(**network)
    raise ValueError(variant)
