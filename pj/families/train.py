"""Paired RealSR adaptation for native diffusion and state-space models."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from sr.data import PairedImages, TrainingPatches
from sr.train import append_csv
from sr.utils import atomic_save, seed_everything, write_json
from .runtime import autocast, build, cpu_state, evaluate, family_environment, source_hash


def learning_rate(training, step):
    warmup = training['warmup_steps']
    if step <= warmup:
        return training['learning_rate'] * step / warmup
    progress = (step - warmup) / (training['max_steps'] - warmup)
    return training['min_learning_rate'] + (training['learning_rate'] - training['min_learning_rate']) * (1 + math.cos(math.pi * progress)) / 2


def optimizer_update(model, parameters, optimizer, scaler, lr, hr, perceptual, config, on_overflow=None):
    """Count one successful update; replay AMP overflows with identical random draws."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if lr.is_cuda else None
    training = config['training']
    for attempt in range(9):
        if attempt:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
        optimizer.zero_grad(set_to_none=True)
        logs = {}
        micro = training['microbatch']
        for offset in range(0, training['batch_size'], micro):
            fraction = min(micro, training['batch_size'] - offset) / training['batch_size']
            with autocast(config, lr.device):
                loss, values = model.objective(lr[offset:offset+micro], hr[offset:offset+micro], perceptual)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; AMP backoff cannot repair the forward objective')
            scaler.scale(loss * fraction).backward()
            for name, value in values.items():
                logs[name] = logs.get(name, 0.) + float(value) * fraction
        scaler.unscale_(optimizer)
        finite = [torch.isfinite(p.grad).all() for p in parameters if p.grad is not None]
        if finite and torch.stack(finite).all():
            scaler.step(optimizer)
            scaler.update()
            return logs
        if not scaler.is_enabled() or attempt == 8:
            raise FloatingPointError('Non-finite gradients after AMP retry limit or with AMP disabled')
        previous_scale = scaler.get_scale()
        # unscale_ records found_inf. update() backs off without optimizer.step;
        # neither Adam state, EMA nor the successful-update counter advances.
        scaler.update()
        current_scale = scaler.get_scale()
        assert current_scale < previous_scale
        if on_overflow is not None:
            on_overflow(dict(attempt=attempt + 1, previous_scale=previous_scale, new_scale=current_scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    training = config['training']
    device = torch.device('cuda')
    seed_everything(training['seed'])
    run = args.run_dir
    if not args.resume and run.exists() and any(run.iterdir()):
        raise FileExistsError(run)
    pairs = PairedImages(args.manifest, 'train', cache_images=training['cache_images'])
    validation = PairedImages(args.manifest, 'val', cache_images=training['validation_cache_images'])
    patches = TrainingPatches(pairs, training['patch_size'], training['max_steps'] * training['batch_size'], training['seed'])
    model = build(config, args.pretrained).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=training['learning_rate'], betas=(.9, .999), weight_decay=0)
    scaler = torch.cuda.amp.GradScaler(enabled=training['amp'])
    perceptual = None
    if config['family'] == 'resshift':
        import lpips
        perceptual = lpips.LPIPS(net='vgg').to(device).eval().requires_grad_(False)
    start, best_step, best_score = 0, 0, -math.inf
    best_state = None
    ema = {k: v.detach().clone() for k, v in model.train_state().items()} if training['ema_decay'] else None
    metadata = dict(format_version=1, family=config['family'], config=config,
        initialization=model.initialization, pretrained=str(args.pretrained.resolve()),
        manifest_sha256=pairs.manifest_sha256, family_source_sha256=source_hash(),
        parameters=sum(p.numel() for p in parameters), total_parameters=sum(p.numel() for p in model.parameters()))
    if args.resume:
        state = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=True)
        assert state['config'] == config and state['family_source_sha256'] == source_hash()
        assert state['manifest_sha256'] == pairs.manifest_sha256 and state['initialization'] == model.initialization
        if 'recovery' in state:
            metadata['recovery'] = state['recovery']
        model.load_train_state(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, best_step, best_score, best_state = state['step'], state['best_step'], state['best_score'], state['best_model']
        ema = {k: v.to(device) for k, v in state['ema'].items()} if state['ema'] is not None else None
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / 'config.json', config)
        write_json(run / 'initialization.json', model.initialization)
        write_json(run / 'environment.json', family_environment(device, config))

    def save(step):
        state = dict(**metadata, step=step, model=cpu_state(model), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), ema={k: v.cpu() for k, v in ema.items()} if ema is not None else None,
            best_step=best_step, best_score=best_score, best_model=best_state,
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        atomic_save(state, run / 'checkpoints/last.pt')
        atomic_save(dict(**metadata, model=best_state, step=best_step, validation_psnr=best_score,
                         selection='EMA' if ema is not None else 'online'), run / 'checkpoints/best.pt')

    def validate():
        online = cpu_state(model) if ema is not None else None
        if ema is not None:
            model.load_train_state(ema)
        _, scores = evaluate(model, validation, device, config, config['sampling']['validation_seed'])
        candidate = cpu_state(model)
        if online is not None:
            model.load_train_state(online)
        return scores, candidate

    if start == 0 and best_state is None:
        scores, best_state = validate()
        best_score = scores['psnr_rgb_db']
        append_csv(run / 'validation.csv', dict(step=0, **scores))
        save(0)
        atomic_save(dict(**metadata, model=best_state, step=0, validation_psnr=best_score,
                         selection='initial'), run / 'checkpoints/initial.pt')
        print('Initial validation', scores, flush=True)
    stop = min(args.stop_after or training['max_steps'], training['max_steps'])
    remaining = Subset(patches, range(start * training['batch_size'], stop * training['batch_size']))
    loader = DataLoader(remaining, batch_size=training['batch_size'], shuffle=False,
        num_workers=training['num_workers'], pin_memory=True,
        generator=torch.Generator().manual_seed(training['seed']), persistent_workers=training['num_workers'] > 0)
    totals, count = {}, 0
    previous = time.perf_counter()
    for step, (lr, hr) in enumerate(loader, start=start + 1):
        model.train()
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        rate = learning_rate(training, step)
        for group in optimizer.param_groups:
            group['lr'] = rate
        def record_overflow(event):
            record = dict(step=step, **event)
            append_csv(run / 'amp_overflow.csv', record)
            print('AMP retry', record, flush=True)

        logs = optimizer_update(model, parameters, optimizer, scaler, lr, hr, perceptual, config, record_overflow)
        if ema is not None:
            with torch.no_grad():
                for name, value in model.train_state().items():
                    if value.is_floating_point():
                        ema[name].lerp_(value.detach(), 1 - training['ema_decay'])
                    else:
                        ema[name].copy_(value)
        for name, value in logs.items():
            totals[name] = totals.get(name, 0.) + value
        count += 1
        if step % training['log_every'] == 0 or step == stop:
            record = dict(step=step, **{k: v/count for k, v in totals.items()}, learning_rate=rate,
                          seconds_per_step=(time.perf_counter() - previous) / count)
            append_csv(run / 'train.csv', record)
            print('Training', record, flush=True)
            totals, count, previous = {}, 0, time.perf_counter()
        del lr, hr
        if step % training['validate_every'] == 0 or step == stop:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            scores, candidate = validate()
            append_csv(run / 'validation.csv', dict(step=step, **scores))
            if scores['psnr_rgb_db'] > best_score:
                best_score, best_step, best_state = scores['psnr_rgb_db'], step, candidate
            save(step)
            print('Validation', step, scores, flush=True)
            previous = time.perf_counter()
    print('Training completed', stop, 'best validation step', best_step, flush=True)


if __name__ == '__main__':
    main()
