"""Native family adapters, explicit initialization and reproducible sampling."""
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from sr.metrics import metric_description, rgb_metrics
from sr.utils import environment, file_hash

ROOT = Path(__file__).resolve().parents[1]


def source_hash():
    digest = hashlib.sha256()
    for directory in ('families', 'sr'):
        for path in sorted((ROOT / directory).rglob('*.py')):
            digest.update(path.relative_to(ROOT).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def state_dict_from(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    key = next((k for k in ('params_ema', 'params', 'state_dict', 'model') if k in payload), None)
    state = payload[key] if key else payload
    assert isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values())
    prefixes = []
    while True:
        prefix = next((p for p in ('module.', '_orig_mod.') if all(k.startswith(p) for k in state)), None)
        if prefix is None:
            break
        state = {k.removeprefix(prefix): v for k, v in state.items()}
        prefixes.append(prefix)
    return state, dict(path=str(path.resolve()), sha256=file_hash(path), state_key=key or 'root', removed_prefixes=prefixes)


class MambaBundle(nn.Module):
    def __init__(self, config, pretrained):
        super().__init__()
        from .mambairv2 import MambaIRv2
        self.config = config
        self.network = MambaIRv2(**config['model'])
        state, self.initialization = state_dict_from(pretrained / 'mambairv2_classicSR_Base_x2.pth')
        self.network.load_state_dict(state, strict=True)
        self.initialization.update(type='official_x2_pretrained', strict=True)

    def forward(self, lr):
        return self.network(lr)

    def objective(self, lr, hr, perceptual=None):
        loss = F.l1_loss(self(lr), hr)
        return loss, dict(loss=loss.detach(), l1=loss.detach())

    def train_state(self):
        return self.network.state_dict()

    def load_train_state(self, state):
        self.network.load_state_dict(state, strict=True)


def transfer_x4_to_native_x2(model, state):
    target = model.state_dict()
    first = 'input_blocks.0.0.weight'
    new_keys = {k for k in target if k.startswith('feature_extractor.')}
    assert set(target) - set(state) == new_keys
    assert not set(state) - set(target)
    changed = [k for k in state if state[k].shape != target[k].shape]
    assert changed == [first]
    assert state[first].shape == (160, 6, 3, 3) and target[first].shape == (160, 35, 3, 3)
    for key, value in state.items():
        if key != first:
            target[key] = value
    # x_t occupies the first three channels. The native x2 condition extractor
    # produces32 new channels; zero their input weights while it initializes.
    target[first].zero_()
    target[first][:, :3].copy_(state[first][:, :3])
    model.load_state_dict(target, strict=True)
    return dict(policy='official native x2 architecture with explicit partial x4-v3 warm start',
        copied_keys=len(state) - 1, copied_elements=sum(v.numel() for k, v in state.items() if k != first),
        new_condition_keys=sorted(new_keys), changed_input_key=first,
        noisy_latent_channels='copied from official x4 input[:, :3]',
        condition_input_channels='32 new channels initialized to zero',
        condition_extractor='native x2 modules, initialized from the training seed', strict_final_load=True)


class ResShiftBundle(nn.Module):
    def __init__(self, config, pretrained):
        super().__init__()
        vendor = Path(__file__).parent / 'vendor/resshift'
        sys.path.insert(0, str(vendor))
        from models.unet import UNetModelSwin
        from models.script_util import create_gaussian_diffusion
        from ldm.models.autoencoder import VQModelTorch
        self.config = config
        self.network = UNetModelSwin(**config['model'])
        state, denoiser = state_dict_from(pretrained / 'resshift_realsrx4_s4_v3.pth')
        transfer = transfer_x4_to_native_x2(self.network, state)
        self.autoencoder = VQModelTorch(**config['autoencoder'])
        state, autoencoder = state_dict_from(pretrained / 'autoencoder_vq_f4.pth')
        self.autoencoder.load_state_dict(state, strict=True)
        self.autoencoder.requires_grad_(False).eval().half()
        self.diffusion = create_gaussian_diffusion(**config['diffusion'])
        self.initialization = dict(type='partial_x4_to_native_x2_transfer',
            denoiser=denoiser, autoencoder=dict(**autoencoder, strict=True, frozen=True), transfer=transfer,
            note='Not an official x2 checkpoint. No x4 output is resized into the x2 benchmark.')

    def train(self, mode=True):
        super().train(mode)
        self.autoencoder.eval()
        return self

    def forward(self, lr):
        height, width = lr.shape[-2:]
        multiple = self.config['sampling']['padding_multiple']
        ph, pw = (-height) % multiple, (-width) % multiple
        if ph or pw:
            if ph >= height or pw >= width:
                raise ValueError('Native reflect padding requires images large enough for the128-pixel LR grid')
            lr = F.pad(lr, (0, pw, 0, ph), mode='reflect')
        y = lr * 2 - 1
        with autocast(self.config, lr.device):
            image = self.diffusion.p_sample_loop(y=y, model=self.network,
                first_stage_model=self.autoencoder, noise=None, noise_repeat=False,
                clip_denoised=False, denoised_fn=None, model_kwargs={'lq': y}, progress=False)
        return (image[..., :2*height, :2*width].clamp(-1, 1).float() + 1) / 2

    def objective(self, lr, hr, perceptual):
        y, target = lr * 2 - 1, hr * 2 - 1
        t = torch.randint(self.diffusion.num_timesteps, (lr.shape[0],), device=lr.device)
        losses, _, z0 = self.diffusion.training_losses(self.network, target, y, t,
            first_stage_model=self.autoencoder, model_kwargs={'lq': y})
        image = self.diffusion.decode_first_stage(z0, self.autoencoder)
        with torch.no_grad():
            z_ref = self.diffusion.encode_first_stage(target, self.autoencoder, up_sample=False)
            reference = self.diffusion.decode_first_stage(z_ref, self.autoencoder)
        perceptual_loss = perceptual(image.float(), reference.float()).mean()
        mse = losses['mse'].mean()
        loss = self.config['loss']['latent_mse_weight'] * mse + self.config['loss']['lpips_weight'] * perceptual_loss
        return loss, dict(loss=loss.detach(), latent_mse=mse.detach(), lpips_vgg=perceptual_loss.detach())

    def train_state(self):
        return self.network.state_dict()

    def load_train_state(self, state):
        self.network.load_state_dict(state, strict=True)


def autocast(config, device):
    return torch.autocast('cuda', dtype=torch.float16) if config['training']['amp'] and device.type == 'cuda' else nullcontext()


def build(config, pretrained):
    return {'mambairv2': MambaBundle, 'resshift': ResShiftBundle}[config['family']](config, Path(pretrained))


def sample_seed(seed, identity):
    return int.from_bytes(hashlib.sha256((str(seed) + '\0' + identity).encode()).digest()[:4], 'little')


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.train_state().items()}


def family_environment(device, config):
    info = environment(device)
    info['family_source_sha256'] = source_hash()
    info['precision'].update(autocast=config['training']['amp'],
        autoencoder_dtype='float16, frozen' if config['family'] == 'resshift' else None)
    for name in ('mamba-ssm', 'transformers', 'xformers', 'lpips', 'einops', 'scipy', 'ninja'):
        try:
            info['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info['packages'][name] = None
    info['randomness'] = 'Per-image hashed sampling seed; native random routing/diffusion retained. Custom CUDA reductions may not guarantee bitwise reproducibility.'
    return info


@torch.inference_mode()
def evaluate(model, pairs, device, config, seed=0, save_callback=None, perceptual=None):
    model.eval()
    rows = []
    for index in range(len(pairs)):
        lr, hr, identity = pairs[index]
        batch = lr.unsqueeze(0).to(device)
        image_seed = sample_seed(seed, identity)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            torch.manual_seed(image_seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(image_seed)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            prediction = model(batch)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - started) * 1000
        assert prediction.shape == (1, *hr.shape)
        result = prediction[0].float().clamp(0, 1).cpu()
        row = dict(id=identity, camera=pairs.samples[index]['camera'], sampling_seed=seed,
            image_seed=image_seed, lr_width=lr.shape[-1], lr_height=lr.shape[-2],
            **rgb_metrics(result, hr, config['evaluation']), forward_ms=elapsed)
        del prediction, batch
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if perceptual is not None:
            row['lpips_alex'] = perceptual((result.unsqueeze(0).to(device)*2-1),
                                        (hr.unsqueeze(0).to(device)*2-1)).item()
        if save_callback:
            save_callback(identity, result)
        rows.append(row)
        print('eval', seed, index + 1, '/', len(pairs), identity, 'psnr', round(row['psnr_rgb_db'], 4), flush=True)
    metrics = ['psnr_rgb_db', 'ssim_rgb', 'forward_ms'] + (['lpips_alex'] if perceptual is not None else [])
    summary = dict(image_count=len(rows), sampling_seed=seed,
                   **{k: statistics.mean(r[k] for r in rows) for k in metrics})
    return rows, summary
