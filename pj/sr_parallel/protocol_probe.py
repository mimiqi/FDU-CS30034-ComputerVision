"""Check collective AMP backoff and RNG replay when only one rank overflows."""
import argparse
from datetime import timedelta
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .common import code_hash, set_step_seed, update, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', local)
    torch.manual_seed(42)

    class TinyObjective(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3)
            self.unused = torch.nn.Parameter(torch.ones(1))
            self.draws = []

        def forward(self, lr, hr):
            noise = torch.rand((), device=device)
            self.draws.append(noise.item())
            loss = torch.nn.functional.mse_loss(self.linear(lr) + noise, hr)
            loss = loss * (100 if rank == world - 1 else 1)
            return loss, dict(loss=loss.detach())

    native = TinyObjective().to(device)
    objective = DDP(native, device_ids=[local], find_unused_parameters=True)
    optimizer = torch.optim.AdamW(objective.parameters(), lr=1e-3, weight_decay=0)
    scaler = torch.cuda.amp.GradScaler(init_scale=32768)
    set_step_seed(42, 123, rank, device)
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    events = []
    update(objective, optimizer, scaler, torch.ones(2, 3, device=device),
        torch.zeros(2, 3, device=device), micro=2, amp=True, on_overflow=events.append)
    assert events and len(native.draws) == len(events) + 1
    assert all(value == native.draws[0] for value in native.draws)
    assert all(int(s['step']) == 1 for s in optimizer.state.values())
    after_cpu, after_gpu = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(gpu_rng, device)
    torch.rand((), device=device)
    assert torch.equal(after_cpu, torch.get_rng_state())
    assert torch.equal(after_gpu, torch.cuda.get_rng_state(device))
    settings = [None] * world
    dist.all_gather_object(settings, dict(scale=scaler.get_scale(), retries=len(events)))
    assert all(s == settings[0] for s in settings)
    for parameter in native.parameters():
        expected = parameter.detach().clone()
        dist.broadcast(expected, src=0)
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    if rank == 0:
        write(args.output, dict(status='passed', world_size=world, parallel_source_sha256=code_hash(),
            one_rank_initiated_overflow=True, retries=len(events), scale=scaler.get_scale(),
            optimizer_steps=1, rng_replay=True, rng_after_update_matches_one_attempt=True,
            all_rank_parameters_identical=True, unused_parameter_supported=True))
        print('Collective AMP retry protocol passed', settings, flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
