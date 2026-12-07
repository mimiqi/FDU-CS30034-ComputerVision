"""Check native forward parity, real backward and full-frame family inference."""
import argparse
import ast
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def native_mamba(path, config):
    from timm.layers import to_2tuple, trunc_normal_
    modules = {name: types.ModuleType(name) for name in
        ('basicsr', 'basicsr.archs', 'basicsr.archs.arch_util', 'basicsr.utils', 'basicsr.utils.registry')}
    modules['basicsr.archs.arch_util'].to_2tuple = to_2tuple
    modules['basicsr.archs.arch_util'].trunc_normal_ = trunc_normal_

    class Registry:
        def register(self):
            return lambda cls: cls

    modules['basicsr.utils.registry'].ARCH_REGISTRY = Registry()
    sys.modules.update(modules)
    module = types.ModuleType('native_mambairv2_reference')
    exec(compile(path.read_text(), str(path), 'exec'), module.__dict__)
    return module.MambaIRv2(**config['model'])


def native_resshift_method(path):
    import torch.nn.functional as F
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ResShiftSampler')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'sample_func')
    scope = dict(F=F, math=math)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
    return scope['sample_func']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='Frozen source root; defaults to working pj')
    args = parser.parse_args()
    if args.source:
        sys.path.insert(0, str(args.source))
    import torch
    from omegaconf import OmegaConf
    from sr.data import read_rgb
    from sr.utils import seed_everything, write_json, file_hash
    from families.runtime import build, autocast, family_environment, source_hash
    from families.train import optimizer_update
    config = json.loads(args.config.read_text())
    family = config['family']
    seed_everything(config['training']['seed'])
    device = torch.device('cuda')
    model = build(config, args.pretrained).to(device)
    initial = model.initialization
    trainable = [p for p in model.parameters() if p.requires_grad]
    reference_check = {}
    model.eval()
    if family == 'mambairv2':
        native = native_mamba(args.references / 'MambaIR/basicsr/archs/mambairv2_arch.py', config).to(device).eval()
        native.load_state_dict(model.train_state(), strict=True)
        native_window = next(m for m in native.modules() if type(m).__name__ == 'WindowAttention')
        adapted_window = next(m for m in model.modules() if type(m).__name__ == 'WindowAttention')
        qkv = torch.randn(130, 256, 522, device=device, requires_grad=True)
        mask = torch.zeros(13, 256, 256, device=device)
        mask[:, :64, 64:] = -100
        expected = native_window(qkv, native.relative_position_index_SA, mask)
        actual = adapted_window(qkv, native.relative_position_index_SA, mask)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        expected_grad, = torch.autograd.grad(expected.square().mean(), qkv)
        actual_grad, = torch.autograd.grad(actual.square().mean(), qkv)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-7)
        reference_check['chunked_windows_130_mask_cycle13_output_max_abs'] = (actual-expected).abs().max().item()
        reference_check['chunked_windows_qkv_grad_max_abs'] = (actual_grad-expected_grad).abs().max().item()
        del qkv, mask, expected, actual, expected_grad, actual_grad, native_window, adapted_window
        for height, width in [(17, 19), (64, 64)]:
            x = torch.rand(1, 3, height, width, device=device)
            with torch.inference_mode():
                torch.manual_seed(123)
                expected = native(x)
                torch.manual_seed(123)
                actual = model(x)
            difference = (actual - expected).abs().max().item()
            assert difference == 0
            reference_check[str((height, width))] = difference
        del native, x, expected, actual
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
        u = torch.randn(1, 4, 31, device=device, requires_grad=True)
        delta = torch.rand_like(u, requires_grad=True)
        a = (-torch.rand(4, 3, device=device)).requires_grad_()
        b = torch.randn(1, 3, 31, device=device, requires_grad=True)
        c = torch.randn_like(b, requires_grad=True)
        inputs = (u, delta, a, b, c)
        expected = selective_scan_ref(*inputs, delta_softplus=True)
        actual = selective_scan_fn(*inputs, delta_softplus=True)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
        ref_grads = torch.autograd.grad(expected.sum(), inputs)
        actual_grads = torch.autograd.grad(actual.sum(), inputs)
        for actual_grad, reference_grad in zip(actual_grads, ref_grads):
            torch.testing.assert_close(actual_grad, reference_grad, rtol=1e-3, atol=1e-3)
        reference_check['selective_scan_forward_and_gradients'] = 'passed against native PyTorch reference'
        del u, delta, a, b, c, inputs, expected, actual, ref_grads, actual_grads
    else:
        method = native_resshift_method(args.references / 'ResShift/sampler.py')
        native = types.SimpleNamespace(configs=OmegaConf.create({'model': {'params': config['model']}}),
            sf=2, padding_offset=128, model=model.network, autoencoder=model.autoencoder, base_diffusion=model.diffusion)
        x = torch.rand(1, 3, 129, 130, device=device)
        with torch.inference_mode():
            torch.manual_seed(123)
            with autocast(config, device):
                expected = (method(native, x * 2 - 1, noise_repeat=False, mask=None).float() + 1) / 2
            torch.manual_seed(123)
            actual = model(x)
        difference = (actual - expected).abs().max().item()
        assert difference == 0
        assert actual.shape == (1, 3, 258, 260)
        reference_check['official_sampler_native_x2_padding_129x130'] = difference
        del native, x, expected, actual
    print('Native reference parity passed', reference_check, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    perceptual = None
    if family == 'resshift':
        import lpips
        perceptual = lpips.LPIPS(net='vgg').to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(trainable, lr=config['training']['learning_rate'], weight_decay=0)
    scaler = torch.cuda.amp.GradScaler(enabled=config['training']['amp'])
    model.train()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    last_logs = None
    for step in range(2):
        size, batch, micro = (config['training'][k] for k in ('patch_size', 'batch_size', 'microbatch'))
        lr = torch.rand(batch, 3, size, size, device=device)
        hr = torch.rand(batch, 3, 2*size, 2*size, device=device)
        last_logs = optimizer_update(model, trainable, optimizer, scaler, lr, hr, perceptual, config)
        print('Native training probe', step + 1, last_logs, flush=True)
    torch.cuda.synchronize()
    training_seconds = (time.perf_counter() - start) / 2
    training_peak = torch.cuda.max_memory_allocated() / 1024**2
    optimizer.zero_grad(set_to_none=True)
    del lr, hr
    # Keep optimizer, loss network and EMA resident as they are in formal training.
    ema = {k: v.clone() for k, v in model.train_state().items()} if config['training']['ema_decay'] else None
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    manifest = json.loads(args.manifest.read_text())
    row = max((r for r in manifest['samples'] if r['split'] == 'val'), key=lambda r:r['lr_size'][0]*r['lr_size'][1])
    image = read_rgb(Path(manifest['data_root']) / row['lr']).unsqueeze(0).to(device)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        torch.manual_seed(123)
        prediction = model(image)
        torch.cuda.synchronize()
        assert list(prediction.shape[-2:][::-1]) == row['hr_size']
        assert torch.isfinite(prediction).all()
    result = dict(status='passed', family=family, native_parity=reference_check,
        family_source_sha256=source_hash(), config_sha256=file_hash(args.config),
        environment=family_environment(device, config),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        initialization=initial, parameters=sum(p.numel() for p in trainable),
        total_parameters=sum(p.numel() for p in model.parameters()),
        train_probe=dict(optimizer_steps=2, global_batch=batch, microbatch=micro, lr_patch=size,
            last_loss=last_logs, seconds_per_step=training_seconds, peak_allocated_mib=training_peak),
        largest_validation_image=dict(id=row['id'], lr_size=row['lr_size'], seconds=time.perf_counter()-start,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            optimizer_and_loss_network_resident=True, ema_resident=ema is not None),
        note='Random-tensor diagnostic updates are discarded. Formal training reloads the untouched documented initialization.')
    write_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
