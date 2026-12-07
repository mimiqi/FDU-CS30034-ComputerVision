"""EDSR-style x2 backbone and controlled fusion variants.

Architectural references are cited in README.md. This is a task-specific
implementation, not an assertion of reproducing published benchmark scores.
"""
from __future__ import annotations

import torch
from torch import nn

VARIANTS = ("base", "mean", "global", "spatial")
MODEL_VARIANTS = (*VARIANTS, "imdn", "swinir_light", "hat_l", "atd_v2")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class MultiScaleFusion(nn.Module):
    def __init__(self, channels: int, bottleneck: int, mode: str):
        super().__init__()
        if mode not in VARIANTS[1:]:
            raise ValueError(f"Invalid fusion mode: {mode}")
        self.mode = mode
        self.reduce = nn.Conv2d(channels, bottleneck, 1)
        self.local = nn.Sequential(nn.Conv2d(bottleneck, bottleneck, 3, padding=1), nn.ReLU())
        self.context = nn.Sequential(nn.Conv2d(bottleneck, bottleneck, 5, padding=2), nn.ReLU())
        self.project = nn.Conv2d(bottleneck, channels, 1)
        self.gate = nn.Conv2d(2 * bottleneck, 2, 1) if mode != "mean" else None

    def fuse(self, local, context):
        if self.gate is None:
            return (local + context) * 0.5
        logits = self.gate(torch.cat((local, context), dim=1))
        if self.mode == "global":
            # Same parameters as spatial fusion; only the spatial sharing differs.
            logits = logits.mean(dim=(-2, -1), keepdim=True)
        weights = logits.softmax(dim=1)
        return weights[:, :1] * local + weights[:, 1:] * context

    def forward(self, x):
        compressed = self.reduce(x)
        return x + self.project(self.fuse(self.local(compressed), self.context(compressed)))


class EDSR(nn.Module):
    def __init__(self, config: dict, variant: str = "base"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Choose one of {VARIANTS}")
        if config["scale"] != 2:
            raise ValueError("Only x2 is supported for this coursework")
        n_blocks, channels = config["n_blocks"], config["n_feats"]
        after = config["fusion_after"]
        if min(n_blocks, channels, config["bottleneck"]) < 1:
            raise ValueError("Model dimensions must be positive")
        if len(set(after)) != len(after) or any(i < 1 or i > n_blocks for i in after):
            raise ValueError("fusion_after must contain unique, one-based block positions")
        if variant != "base" and not after:
            raise ValueError("Fusion variants need at least one insertion point")
        self.variant = variant
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList(ResidualBlock(channels) for _ in range(n_blocks))
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        # Build the shared backbone first, preserving its initialization across variants.
        self.fusions = nn.ModuleDict({
            str(i): MultiScaleFusion(channels, config["bottleneck"], variant)
            for i in sorted(after)
        } if variant != "base" else {})

    def forward(self, lr):
        if lr.ndim != 4 or lr.shape[1] != 3:
            raise ValueError("Expected an N x 3 x H x W RGB tensor")
        shallow = self.head(lr - 0.5)
        features = shallow
        for index, block in enumerate(self.blocks, start=1):
            features = block(features)
            if str(index) in self.fusions:
                features = self.fusions[str(index)](features)
        return self.upsample(shallow + self.body_tail(features)) + 0.5


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_model(config: dict, variant: str):
    if variant in VARIANTS:
        if config.get("architecture", "edsr") != "edsr":
            raise ValueError("EDSR variant requires an EDSR configuration")
        return EDSR(config, variant)
    if config.get("architecture") != variant or config.get("scale") != 2:
        raise ValueError("Model architecture, variant and x2 scale must agree")
    if variant == "imdn":
        from .backbones.imdn import IMDN
        return IMDN(nf=config.get("n_feats", 64), upscale=2)
    if variant == "swinir_light":
        from .backbones.swinir import SwinIR
        return SwinIR(upscale=2, in_chans=3, img_size=64, window_size=8,
                      img_range=1., depths=[6, 6, 6, 6], embed_dim=60,
                      num_heads=[6, 6, 6, 6], mlp_ratio=2,
                      upsampler="pixelshuffledirect", resi_connection="1conv")
    if variant in {"hat_l", "atd_v2"}:
        from .backbones.large import build_large
        return build_large(config, variant)
    raise ValueError(f"Choose one of {MODEL_VARIANTS}")


def load_pretrained(model, path):
    """Strictly import official state dictionaries, preserving their provenance."""
    from pathlib import Path
    from .utils import file_hash
    payload = torch.load(path, map_location="cpu", weights_only=True)
    key = next((key for key in ("params_ema", "params", "model", "state_dict") if key in payload), None)
    raw = payload[key] if key else payload
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, torch.Tensor) for v in raw.values()):
        raise ValueError("Expected a tensor state dictionary")
    state = {name.removeprefix("module."): value for name, value in raw.items()}
    if len(state) != len(raw):
        raise ValueError("Duplicate state keys after removing DataParallel prefix")
    model.load_state_dict(state, strict=True)
    return {"path": str(Path(path).resolve()), "sha256": file_hash(path),
            "state_key": key or "root", "strict": True,
            "parent_step": payload.get("step") if key else None}


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = build_model(checkpoint["config"]["model"], checkpoint["variant"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), checkpoint

