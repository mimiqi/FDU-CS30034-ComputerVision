"""Force real CUDA AMP overflow and verify exact RNG replay and update accounting."""
import argparse
import copy
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    import torch
    from families.train import optimizer_update
    from families.runtime import source_hash
    from sr.utils import seed_everything, write_json

    class Objective(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 3)
            self.draws = []

        def objective(self, lr, hr, unused):
            noise = torch.rand((), device=lr.device)
            self.draws.append(noise.item())
            loss = torch.nn.functional.mse_loss(self.layer(lr) + noise, hr)
            return loss, dict(loss=loss.detach())

    seed_everything(123)
    model = Objective().cuda()
    reference = copy.deepcopy(model)
    lr, hr = torch.ones(8, 3, device='cuda'), torch.zeros(8, 3, device='cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0)
    scaler = torch.cuda.amp.GradScaler(init_scale=2**22)
    reference_scaler = torch.cuda.amp.GradScaler(init_scale=128)
    config = dict(training=dict(batch_size=8, microbatch=2, amp=True))
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    events = []
    optimizer_update(model, list(model.parameters()), optimizer, scaler, lr, hr, None, config, events.append)
    assert events, 'Diagnostic did not force an overflow'
    actual_cpu_rng, actual_gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    assert len(model.draws) == 4 * (len(events) + 1)
    assert all(model.draws[start:start+4] == model.draws[:4] for start in range(0, len(model.draws), 4))
    assert all(int(s['step']) == 1 for s in optimizer.state.values())
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(gpu_rng)
    optimizer_update(reference, list(reference.parameters()), reference_optimizer, reference_scaler, lr, hr, None, config)
    assert torch.equal(actual_cpu_rng, torch.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(actual_gpu_rng, torch.cuda.get_rng_state_all()))
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    write_json(args.output, dict(status='passed', family_source_sha256=source_hash(),
        forced_overflows=events, successful_optimizer_steps=1,
        rng_replayed=True, rng_after_update_matches_single_attempt=True,
        all_attempts_used_identical_random_draws=True,
        parameters_match_low_scale_reference=True))
    print(json.dumps(dict(status='passed', overflow_retries=len(events))), flush=True)


if __name__ == '__main__':
    main()
