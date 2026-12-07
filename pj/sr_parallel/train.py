"""Resume fixed-batch RealSR training with synchronized distributed objectives."""
import argparse
import csv
from datetime import timedelta
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .common import (FAMILIES, Objective, RankPatches, Task, activate, code_hash, cpu_state,
    mean_logs, read, set_step_seed, update, validation, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=15))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', local)
    plan, spec, config = activate(args.experiment, args.variant)
    from sr.data import PairedImages, TrainingPatches
    from sr.train import append_csv
    from sr.utils import atomic_save, environment, file_hash, seed_everything
    training = config['training']
    seed_everything(training['seed'])
    assert training['batch_size'] % world == 0
    local_batch = training['batch_size'] // world
    micro = min(training.get('microbatch', local_batch), local_batch)
    run = args.experiment / 'runs' / args.variant
    state = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=True)
    assert state['config'] == config and state['manifest_sha256'] == file_hash(Path(plan['manifest']))
    assert state.get('family_source_sha256', state.get('source_sha256')) == spec['core_sha256']
    if state.get('parallel_execution'):
        assert state['parallel_execution']['source_sha256'] == code_hash()
        assert state['parallel_execution']['world_size'] == world
    else:
        assert state['migration']['parallel_source_sha256'] == code_hash()
    task = Task(config, args.variant, spec['pretrained']).to(device)
    assert task.initialization == state['initialization']
    task.load_train_state(state['model'])
    objective = Objective(task).to(device)
    parameters = [p for p in objective.parameters() if p.requires_grad]
    optimizer_class = torch.optim.AdamW if args.variant in FAMILIES else torch.optim.Adam
    optimizer = optimizer_class(parameters, lr=training['learning_rate'], betas=(.9, .999), weight_decay=0)
    scheduler = None
    if args.variant not in FAMILIES:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
            T_max=training['max_steps'], eta_min=training['min_learning_rate'])
    optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(state['scheduler'])
    amp = training.get('amp', False)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    if 'scaler' in state:
        scaler.load_state_dict(state['scaler'])
    ema = {key: value.to(device) for key, value in state['ema'].items()} if state.get('ema') is not None else None
    start, best_step = state['step'], state['best_step']
    best_score = state['best_score'] if args.variant in FAMILIES else state['best_psnr']
    best_state = state['best_model'] if rank == 0 else None
    keys = ('format_version', 'variant', 'family', 'config', 'manifest_sha256', 'source_sha256',
        'family_source_sha256', 'parameters', 'total_parameters', 'initialization', 'pretrained', 'recovery', 'migration')
    metadata = {key: state[key] for key in keys if key in state}
    execution = dict(source_sha256=code_hash(), world_size=world, global_batch=training['batch_size'],
        local_batch=local_batch, microbatch=micro, rng_policy=plan['rng_policy'],
        dataloader_workers_per_rank=0, image_tiling=False, checkpoint_write_rank=0,
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
    metadata['parallel_execution'] = execution
    del state
    objective = DDP(objective, device_ids=[local], broadcast_buffers=False, find_unused_parameters=True)
    if rank == 0:
        print('Distributed resume', args.variant, 'step', start, execution, flush=True)
        info = environment(device)
        if args.variant in FAMILIES:
            from families.runtime import family_environment
            info = family_environment(device, config)
        write(run / 'environment.json', dict(info, parallel_execution=execution))
        write(run / 'parallel_execution.json', execution)
    pairs = PairedImages(Path(plan['manifest']), 'train', cache_images=training['cache_images'])
    val_pairs = PairedImages(Path(plan['manifest']), 'val', cache_images=training['validation_cache_images'])
    patches = TrainingPatches(pairs, training['patch_size'], training['max_steps']*training['batch_size'], training['seed'])

    def validate():
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        online = cpu_state(task) if ema is not None else None
        if ema is not None:
            task.load_train_state(ema)
        _, scores = validation(task, val_pairs, device, rank, world)
        candidate = cpu_state(task) if rank == 0 else None
        if online is not None:
            task.load_train_state(online)
        return scores, candidate

    def save(step):
        if rank != 0:
            return
        current = dict(**metadata, step=step, model=cpu_state(task), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), ema={k: v.cpu() for k, v in ema.items()} if ema is not None else None,
            best_step=best_step, best_model=best_state,
            torch_rng=torch.get_rng_state(), cuda_rng=[torch.cuda.get_rng_state(device)])
        if args.variant in FAMILIES:
            current['best_score'] = best_score
        else:
            current.update(best_psnr=best_score, scheduler=scheduler.state_dict(), log_sum=0., log_count=0, log_seconds=0.)
        atomic_save(current, run / 'checkpoints/last.pt')
        atomic_save(dict(**metadata, model=best_state, step=best_step, validation_psnr=best_score,
            selection='EMA' if ema is not None else 'online'), run / 'checkpoints/best.pt')

    if not (run / 'resume_validation.json').exists():
        scores, _ = validate()
        parent = read(run / 'migration.json')['parent_validation']
        difference = abs(scores['psnr_rgb_db'] - float(parent['psnr_rgb_db']))
        assert difference < (2e-4 if args.variant in FAMILIES else 1e-7), (scores, parent)
        if rank == 0:
            write(run / 'resume_validation.json', dict(status='passed', step=start, **scores,
                parent=parent, psnr_abs_difference=difference, all_images_once=True, parallel_execution=execution))
            print('Full distributed resume validation passed', scores, flush=True)
    stop = min(args.stop_after or training['max_steps'], training['max_steps'])
    subset = RankPatches(patches, start, stop, training['batch_size'], world, rank)
    loader = DataLoader(subset, batch_size=local_batch, shuffle=False, num_workers=0, pin_memory=True,
        generator=torch.Generator().manual_seed(training['seed']))
    totals, count = {}, 0
    dist.barrier()
    previous = time.perf_counter()
    for step, (lr, hr) in enumerate(loader, start=start + 1):
        objective.train()
        set_step_seed(training['seed'], step, rank, device)
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        if args.variant in FAMILIES:
            from families.train import learning_rate
            rate = learning_rate(training, step)
            for group in optimizer.param_groups:
                group['lr'] = rate
        else:
            rate = optimizer.param_groups[0]['lr']

        def overflow(event):
            if rank == 0:
                append_csv(run / 'amp_overflow.csv', dict(step=step, **event))
                print('Synchronized AMP retry', step, event, flush=True)

        logs = update(objective, optimizer, scaler, lr, hr, micro, amp, overflow)
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            with torch.no_grad():
                for name, value in task.train_state().items():
                    if value.is_floating_point():
                        ema[name].lerp_(value.detach(), 1 - training['ema_decay'])
                    else:
                        ema[name].copy_(value)
        logs = mean_logs(logs, device, world)
        for name, value in logs.items():
            totals[name] = totals.get(name, 0.) + value
        count += 1
        if step % training['log_every'] == 0 or step == stop:
            record = dict(step=step, **{key: value/count for key, value in totals.items()}, learning_rate=rate,
                seconds_per_step=(time.perf_counter()-previous)/count)
            if rank == 0:
                append_csv(run / 'train.csv', record)
                print('Training', record, flush=True)
                write(run / 'distributed_status.json', dict(status='training', **record, **execution))
            totals, count, previous = {}, 0, time.perf_counter()
        del lr, hr
        if step % training['validate_every'] == 0 or step == stop:
            scores, candidate = validate()
            if scores['psnr_rgb_db'] > best_score:
                best_score, best_step, best_state = scores['psnr_rgb_db'], step, candidate
            if rank == 0:
                # Retain the original column order across the migration boundary.
                # Native and regression trainers originally used different orders.
                with (run / 'validation.csv').open(newline='') as stream:
                    fields = next(csv.reader(stream))
                record = dict(step=step, **scores)
                assert set(fields) == set(record)
                append_csv(run / 'validation.csv', {key: record[key] for key in fields})
                print('Validation', step, scores, flush=True)
            save(step)
            dist.barrier()
            previous = time.perf_counter()
    if rank == 0:
        print('Distributed training complete', stop, 'selected step', best_step, flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
