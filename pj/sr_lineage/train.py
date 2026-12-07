"""Independent common-random-start SwinIR/HAT runs with full-image validation."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from sr.data import PairedImages, TrainingPatches
from sr.engine import evaluate_pairs
from sr.model import parameter_count
from sr.train import append_csv, cpu_state, rewind_log
from sr.utils import atomic_save, environment, file_hash, seed_everything, write_json
from .common import check_identity, code_hash, record, tree_hash
from .models import initialize
from .diagnostics import ModuleDiagnostics


def train(experiment, name, stop_after=None, device_name='cuda'):
    experiment = Path(experiment)
    plan = check_identity(experiment)
    task = next(t for t in plan['tasks'] if t['name'] == name)
    cfg = json.loads((experiment / 'configs' / (name + '.json')).read_text())
    training = cfg['training']
    device = torch.device(device_name)
    seed_everything(training['seed'])
    parent_info = task.get('parent') or plan['parents'][task['family']]
    if (file_hash(parent_info['path']) != parent_info['sha256'] or
            tree_hash(Path(parent_info['source']) / 'sr') != parent_info['source_sha256']):
        raise ValueError('Original parent checkpoint or source changed')
    parent = torch.load(parent_info['path'], map_location='cpu', weights_only=True)
    if (parent['source_sha256'] != parent_info['source_sha256'] or
            parent['manifest_sha256'] != plan['manifest_sha256']):
        raise ValueError('Parent provenance disagrees with experiment plan')
    module_seed = task.get('module_seed', plan['module_seed'])
    model = initialize(cfg['model'], task['variant'], parent, module_seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training['learning_rate'], betas=tuple(training['betas']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=training['max_steps'], eta_min=training['min_learning_rate'])
    # Architecture construction must not change the subsequent RNG stream.
    seed_everything(training['seed'])
    run = experiment / 'runs' / name
    run.mkdir(parents=True, exist_ok=True)
    last = run / 'checkpoints/last.pt'
    metadata = dict(format_version='swin_hat_lineage_v1', variant=task['variant'], config=cfg,
        manifest_sha256=plan['manifest_sha256'], source_sha256=code_hash(),
        parameters=parameter_count(model), parent=parent_info, module_seed=module_seed)
    start, best_step, best_psnr, best_model = 0, 0, -math.inf, None
    log_sum, log_count, log_seconds = 0., 0, 0.
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if any(state.get(k) != metadata[k] for k in metadata):
            raise ValueError('Resume config/source/parent identity changed')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best_step, best_psnr = state['step'], state['best_step'], state['best_psnr']
        best_model = state['best_model']
        log_sum, log_count, log_seconds = state['log_sum'], state['log_count'], state['log_seconds']
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        for file in ('train.csv', 'validation.csv', 'module_diagnostics.csv'):
            rewind_log(run / file, start)
    elif any(run.iterdir()):
        raise FileExistsError('Nonempty run has no recoverable checkpoint')
    write_json(run / 'config.json', cfg)
    write_json(run / ('resume_environment.json' if last.exists() else 'environment.json'),
               {**environment(device), 'refinement_source_sha256': code_hash()})
    pairs = PairedImages(plan['manifest'], 'train', plan['data_root'],
                         cache_images=training['cache_images'])
    validation = PairedImages(plan['manifest'], 'val', plan['data_root'], cache_images=41)

    def validate():
        begin = time.perf_counter()
        rows, scores = evaluate_pairs(model, validation, device, cfg['evaluation'])
        scores['validation_seconds'] = time.perf_counter() - begin
        return rows, scores

    def save(step):
        state = dict(**metadata, model=cpu_state(model), step=step,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            best_step=best_step, best_psnr=best_psnr, best_model=best_model,
            log_sum=log_sum, log_count=log_count, log_seconds=log_seconds,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        atomic_save(state, last)
        atomic_save(dict(**metadata, model=best_model, step=best_step,
            validation_psnr=best_psnr), run / 'checkpoints/best.pt')

    # Recover best.pt if a previous process stopped between atomic checkpoint writes.
    if best_model is not None:
        atomic_save(dict(**metadata, model=best_model, step=best_step,
            validation_psnr=best_psnr), run / 'checkpoints/best.pt')
    if best_model is None:
        _, scores = validate()
        append_csv(run / 'validation.csv', {'step': 0, **scores})
        best_psnr, best_model = scores['psnr_rgb_db'], cpu_state(model)
        save(0)
        atomic_save(dict(**metadata, model=best_model, step=0,
            validation_psnr=best_psnr), run / 'checkpoints/initial.pt')
        print(f'{name} initial={best_psnr:.6f}', flush=True)
    stop = training['max_steps'] if stop_after is None else stop_after
    if not 1 <= stop <= training['max_steps']:
        raise ValueError('stop_after outside the predeclared schedule')
    if start >= stop:
        return
    patches = TrainingPatches(pairs, training['patch_size'],
        training['max_steps'] * training['batch_size'], training['seed'])
    loader = DataLoader(Subset(patches, range(start * training['batch_size'], stop * training['batch_size'])),
        batch_size=training['batch_size'], shuffle=False, drop_last=True,
        num_workers=training['num_workers'], pin_memory=device.type == 'cuda',
        generator=torch.Generator().manual_seed(training['seed']),
        persistent_workers=training['num_workers'] > 0)
    model.train()
    started = time.perf_counter()
    for step, (lr, hr) in enumerate(loader, start=start + 1):
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        every = training.get('module_diagnostics_every', 0)
        diagnostics = ModuleDiagnostics(model) if every and (step == 1 or step % every == 0) else None
        prediction = model(lr)
        loss = torch.nn.functional.l1_loss(prediction, hr)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at {step}')
        loss.backward()
        finite = [p.grad.isfinite().all() for p in model.parameters() if p.grad is not None]
        if not finite or not torch.stack(finite).all():
            raise FloatingPointError(f'Nonfinite gradients at {step}')
        if diagnostics is not None:
            for row in diagnostics.finish(step):
                append_csv(run / 'module_diagnostics.csv', row)
        lr_used = optimizer.param_groups[0]['lr']
        optimizer.step()
        scheduler.step()
        log_sum += loss.item()
        log_count += 1
        log_seconds += time.perf_counter() - started
        if step % training['log_every'] == 0 or step == stop:
            row = dict(step=step, l1=log_sum / log_count, learning_rate=lr_used,
                       seconds_per_step=log_seconds / log_count)
            append_csv(run / 'train.csv', row)
            print(name, row, flush=True)
            log_sum, log_count, log_seconds = 0., 0, 0.
            record(experiment / 'status' / (name + '.json'),
                   dict(status='training', name=name, max_steps=training['max_steps'], **row))
        if step % training['validate_every'] == 0 or step == stop:
            del prediction, loss, lr, hr
            _, scores = validate()
            append_csv(run / 'validation.csv', dict(step=step, **scores))
            if scores['psnr_rgb_db'] > best_psnr:
                best_psnr, best_step, best_model = scores['psnr_rgb_db'], step, cpu_state(model)
            save(step)
            print(name, 'validation', step, scores, 'best_step', best_step, flush=True)
            model.train()
        started = time.perf_counter()
    record(run / 'training_complete.json', dict(status='complete' if stop == training['max_steps'] else 'paused_at_step',
        step=stop, best_step=best_step, validation_psnr=best_psnr, source_sha256=code_hash()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    train(args.experiment, args.task, args.stop_after, args.device)
