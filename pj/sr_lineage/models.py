"""Author HAT modules, with explicit CAB/OCAB ablations and common random starts.

Every model is constructed as an untrained full window16 HAT before removing
optional modules. This preserves constructor RNG and all common parameter
values. Window8 takes the central relative-offset15x15 table from31x31.
No learned model output is used to initialize a different experiment.
"""
import torch
from torch import nn

from sr.backbones.hat import HAB, window_partition, window_reverse
from sr.backbones.large import HATx2

CONDITIONS = {
    'swin_w8': dict(window=8, cab=False, oca=False),
    'swin_w16': dict(window=16, cab=False, oca=False),
    'cab_w16': dict(window=16, cab=True, oca=False),
    'oca_w16': dict(window=16, cab=False, oca=True),
    'hat_w16': dict(window=16, cab=True, oca=True),
}


class WithoutOCA(nn.Module):
    def forward(self, x, x_size, rpi):
        return x


class WithoutCAB(HAB):
    """Author HAB with only its CAB branch removed; remaining operations match."""
    def forward(self, x, x_size, rpi_sa, attn_mask):
        h, w = x_size
        b, _, c = x.shape
        shortcut = x
        x = self.norm1(x).view(b, h, w, c)
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x, attn_mask = x, None
        windows = window_partition(shifted_x, self.window_size).view(-1, self.window_size**2, c)
        attended = self.attn(windows, rpi=rpi_sa, mask=attn_mask)
        shifted_x = window_reverse(attended.view(-1, self.window_size, self.window_size, c),
                                   self.window_size, h, w)
        if self.shift_size > 0:
            shifted_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x = shortcut + self.drop_path(shifted_x.view(b, h*w, c))
        return x + self.drop_path(self.mlp(self.norm2(x)))


def network_arguments(config):
    args = dict(config['network'])
    if args.get('upscale') != 2 or args.get('in_chans') != 3:
        raise ValueError('This experiment requires genuine RGB x2')
    if 'window_size' in args:
        raise ValueError('Window size is fixed by the condition, not a second configuration key')
    return args


def build(config, condition, parent=None):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    profile = CONDITIONS[condition]
    model = HATx2(window_size=16,
        activation_checkpoint=config.get('activation_checkpoint', True),
        attention_window_batch_size=config.get('attention_window_batch_size', 64),
        **network_arguments(config))
    if parent is not None:
        if parent['step'] != 0 or parent['initialization_type'] != 'random_untrained_full_hat_w16':
            raise ValueError('Initialization must be a declared untrained common random template')
        if parent['model_config'] != config:
            raise ValueError('Template and condition scaffold differ')
        model.load_state_dict(parent['model'], strict=True)
    for group in model.layers:
        for block in group.residual_group.blocks:
            if not profile['cab']:
                block.conv_block = None
                block.__class__ = WithoutCAB
            if profile['window'] == 8:
                original = block.attn.relative_position_bias_table
                heads = block.attn.num_heads
                # Offsets[-7,7] are the central15x15 subset of offsets[-15,15].
                block.attn.relative_position_bias_table = nn.Parameter(
                    original.detach().view(31, 31, heads)[8:23, 8:23].reshape(225, heads).clone())
                block.attn.window_size = (8, 8)
                block.window_size = 8
                block.shift_size = 4 if block.shift_size else 0
        if not profile['oca']:
            group.residual_group.overlap_attn = WithoutOCA()
    model.window_size = profile['window']
    model.shift_size = profile['window'] // 2
    model.relative_position_index_SA = model.calculate_rpi_sa()
    model.lineage_condition = condition
    return model


def initialize(config, condition, parent, module_seed=None):
    # All tensors are imported from the same untrained template before ablation.
    return build(config, condition, parent)


def state_hash(model):
    import hashlib
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def common_parameters_equal(model, parent):
    reference = parent['model']
    checked = 0
    for name, value in model.named_parameters():
        target = reference[name]
        if name.endswith('attn.relative_position_bias_table') and model.window_size == 8:
            target = target.view(31, 31, -1)[8:23,8:23].reshape_as(value)
        if not torch.equal(value.detach().cpu(), target):
            raise ValueError('Common initialization differs: ' + name)
        checked += value.numel()
    return checked
