"""Compare distributed global-batch gradients and time real native objectives."""
import argparse
from contextlib import nullcontext
import copy
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .common import (FAMILIES, Objective, Task, activate, code_hash, cpu_state,
                     set_step_seed, update, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--max-frame', action='store_true')
    args = parser.parse_args()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', local)
    plan, spec, config = activate(args.experiment, args.variant)
    from sr.utils import seed_everything, file_hash
    from sr.data import PairedImages, TrainingPatches, read_rgb
    seed_everything(config['training']['seed'])
    task = Task(config, args.variant, spec['pretrained']).to(device)
    objective = Objective(task).to(device).train()
    reference = copy.deepcopy(objective) if rank == 0 else None
    optimizer_class = torch.optim.AdamW if args.variant in FAMILIES else torch.optim.Adam
    optimizer = optimizer_class([p for p in objective.parameters() if p.requires_grad],
        lr=config['training']['learning_rate'], weight_decay=0)
    amp = config['training'].get('amp', False)
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=128)
    batch = config['training']['batch_size']
    assert batch % world == 0
    local_batch = batch // world
    micro = min(config['training'].get('microbatch', local_batch), local_batch)
    pairs = PairedImages(Path(plan['manifest']), 'train', cache_images=0)
    patches = TrainingPatches(pairs, config['training']['patch_size'], batch, config['training']['seed'])
    bank = [patches[i] for i in range(batch)]
    all_lr = torch.stack([p[0] for p in bank]).to(device)
    all_hr = torch.stack([p[1] for p in bank]).to(device)
    lr, hr = all_lr[rank*local_batch:(rank+1)*local_batch], all_hr[rank*local_batch:(rank+1)*local_batch]
    if world > 1:
        objective = DDP(objective, device_ids=[local], broadcast_buffers=False, find_unused_parameters=True)
    reference_gradients, reference_parameters = None, None
    if rank == 0:
        parameters = [p for p in reference.parameters() if p.requires_grad]
        reference_optimizer = optimizer_class(parameters, lr=config['training']['learning_rate'], weight_decay=0)
        reference_scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=128)
        reference_gradients = [torch.zeros_like(p, device='cpu') for p in parameters]
        for simulated_rank in range(world):
            reference_optimizer.zero_grad(set_to_none=True)
            set_step_seed(config['training']['seed'], 1, simulated_rank, device)
            xs = all_lr[simulated_rank*local_batch:(simulated_rank+1)*local_batch]
            ys = all_hr[simulated_rank*local_batch:(simulated_rank+1)*local_batch]
            for offset in range(0, local_batch, micro):
                with torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext():
                    loss, _ = reference(xs[offset:offset+micro], ys[offset:offset+micro])
                reference_scaler.scale(loss * min(micro, local_batch-offset) / local_batch).backward()
            reference_scaler.unscale_(reference_optimizer)
            for target, parameter in zip(reference_gradients, parameters):
                if parameter.grad is not None:
                    assert torch.isfinite(parameter.grad).all()
                    target.add_(parameter.grad.detach().cpu() / world)
            if amp:
                reference_scaler.update(new_scale=128.)
        for parameter, gradient in zip(parameters, reference_gradients):
            parameter.grad = gradient.to(device)
        reference_optimizer.step()
        reference_parameters = [p.detach().cpu().clone() for p in parameters]
        del reference, reference_optimizer, reference_scaler, parameters, parameter, gradient, loss
        gc.collect()
        torch.cuda.empty_cache()
    dist.barrier()
    actual_gradients = []
    set_step_seed(config['training']['seed'], 1, rank, device)
    update(objective, optimizer, scaler, lr, hr, micro, amp,
        on_gradients=(lambda parameters: actual_gradients.extend(
            torch.zeros_like(p, device='cpu') if p.grad is None else p.grad.detach().cpu().clone()
            for p in parameters)) if rank == 0 else None)
    comparison = None
    if rank == 0:
        squared_error = sum(float((a-r).square().sum()) for a, r in zip(actual_gradients, reference_gradients))
        squared_norm = sum(float(r.square().sum()) for r in reference_gradients)
        relative = (squared_error / max(squared_norm, 1e-30)) ** .5
        assert relative < (.02 if amp else .001), relative
        parameter_error = max(float((p.detach().cpu()-r).abs().max())
            for p, r in zip([p for p in task.parameters() if p.requires_grad], reference_parameters))
        assert parameter_error < 2 * config['training']['learning_rate'] + 1e-6
        comparison = dict(gradient_relative_l2=relative, parameter_update_max_abs=parameter_error,
            reference='Serial simulation of all rank shards, identical per-rank RNG and microbatches; average gradients before one native Adam/AdamW update.')
        del reference_gradients, actual_gradients, reference_parameters
        print('Gradient/update comparison passed', comparison, flush=True)
    dist.barrier()
    ema = {k: v.detach().clone() for k, v in task.train_state().items()} if config['training'].get('ema_decay') else None
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for step in range(2, args.steps + 4):
        set_step_seed(config['training']['seed'], step, rank, device)
        torch.cuda.synchronize()
        dist.barrier()
        started = time.perf_counter()
        update(objective, optimizer, scaler, lr, hr, micro, amp)
        if ema is not None:
            with torch.no_grad():
                for name, value in task.train_state().items():
                    if value.is_floating_point():
                        ema[name].lerp_(value.detach(), 1 - config['training']['ema_decay'])
                    else:
                        ema[name].copy_(value)
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if step >= 4:
            durations.append(elapsed.item())
    assert len(durations) == args.steps
    result = dict(status='passed', variant=args.variant, world_size=world, global_batch=batch,
        local_batch=local_batch, microbatch=micro, amp=amp, benchmark_loss_scale=128 if amp else None,
        measured_steps=args.steps, warmup_steps=2, seconds_per_step=sum(durations)/len(durations),
        samples_per_second=batch/(sum(durations)/len(durations)), seconds=durations,
        training_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
        gradient_comparison=comparison, parallel_source_sha256=code_hash(), core_source_sha256=spec['core_sha256'],
        update_module_sha256=file_hash(Path(__file__).with_name('common.py')),
        manifest_sha256=file_hash(Path(plan['manifest'])), gpu=torch.cuda.get_device_name(device),
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        note='Real paired patches cached on GPU for timing; native loss/optimizer/EMA included. Diagnostic updates discarded. No throughput guarantee for the complete training/validation pipeline.')
    if args.max_frame:
        optimizer.zero_grad(set_to_none=True)
        del all_lr, all_hr, lr, hr
        task.eval()
        gc.collect()
        torch.cuda.empty_cache()
        manifest = json.loads(Path(plan['manifest']).read_text())
        row = max((r for r in manifest['samples'] if r['split'] == 'val'), key=lambda r:r['lr_size'][0]*r['lr_size'][1])
        image = read_rgb(Path(manifest['data_root']) / row['lr']).unsqueeze(0).to(device)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            torch.manual_seed(123)
            prediction = task(image)
            torch.cuda.synchronize()
            assert torch.isfinite(prediction).all() and list(prediction.shape[-2:][::-1]) == row['hr_size']
        result['largest_validation_frame'] = dict(id=row['id'], seconds=time.perf_counter()-started,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            optimizer_loss_network_and_ema_resident=True, image_tiling=False)
    if rank == 0:
        write(args.output, result)
        print('BENCHMARK', args.variant, world, result['seconds_per_step'], flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
