import csv
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

FAMILIES = ('mambairv2', 'resshift')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def code_hash():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def activate(experiment, variant):
    plan = read(experiment / 'plan.json')
    task = plan['tasks'][variant]
    sys.path.insert(0, task['core_source'])
    from sr.utils import source_hash
    if variant in FAMILIES:
        from families.runtime import source_hash
    assert source_hash() == task['core_sha256']
    return plan, task, read(experiment / 'configs' / (variant + '.json'))


def sample_indices(start_step, batch, world, rank, count):
    assert batch % world == 0 and 0 <= rank < world
    local = batch // world
    return [((start_step + index // local) * batch + rank * local + index % local)
            for index in range(count)]


class RankPatches(torch.utils.data.Dataset):
    def __init__(self, patches, start_step, stop_step, batch, world, rank):
        self.patches, self.start, self.batch = patches, start_step, batch
        self.local, self.rank = batch // world, rank
        self.length = (stop_step - start_step) * self.local

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        item = (self.start + index // self.local) * self.batch + self.rank * self.local + index % self.local
        return self.patches[item]


class PairView:
    def __init__(self, pairs, rank, world):
        self.pairs = pairs
        self.indices = list(range(rank, len(pairs), world))
        self.samples = [pairs.samples[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.pairs[self.indices[index]]


class Task(nn.Module):
    def __init__(self, config, variant, pretrained):
        super().__init__()
        self.config, self.variant = config, variant
        if variant in FAMILIES:
            from families.runtime import build
            self.native = build(config, Path(pretrained))
            self.initialization = self.native.initialization
        else:
            from sr.model import build_model, load_pretrained
            self.native = build_model(config['model'], variant)
            self.initialization = load_pretrained(self.native, Path(pretrained))

    def forward(self, image):
        return self.native(image)

    def train_state(self):
        return self.native.train_state() if self.variant in FAMILIES else self.native.state_dict()

    def load_train_state(self, state):
        if self.variant in FAMILIES:
            self.native.load_train_state(state)
        else:
            self.native.load_state_dict(state, strict=True)


class Objective(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.perceptual = None
        if task.variant == 'resshift':
            import lpips
            self.perceptual = lpips.LPIPS(net='vgg').eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self

    def forward(self, lr, hr):
        if self.task.variant in FAMILIES:
            return self.task.native.objective(lr, hr, self.perceptual)
        loss = F.l1_loss(self.task(lr), hr)
        return loss, dict(l1=loss.detach())


def set_step_seed(seed, step, rank, device):
    value = int.from_bytes(hashlib.sha256(f'{seed}\0{step}\0{rank}'.encode()).digest()[:4], 'little')
    torch.manual_seed(value)
    if device.type == 'cuda':
        torch.cuda.manual_seed(value)


def all_finite(value, device, collective):
    flag = torch.as_tensor(bool(value), dtype=torch.int32, device=device)
    if collective:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def update(objective, optimizer, scaler, lr, hr, micro, amp, on_overflow=None, on_gradients=None):
    distributed = isinstance(objective, DDP)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(lr.device) if lr.is_cuda else None
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    for attempt in range(9):
        if attempt:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, lr.device)
        optimizer.zero_grad(set_to_none=True)
        logs = {}
        for offset in range(0, len(lr), micro):
            fraction = min(micro, len(lr) - offset) / len(lr)
            synchronize = not distributed or offset + micro >= len(lr)
            with nullcontext() if synchronize else objective.no_sync():
                with torch.autocast('cuda', dtype=torch.float16) if amp else nullcontext():
                    loss, values = objective(lr[offset:offset+micro], hr[offset:offset+micro])
                if not all_finite(torch.isfinite(loss), lr.device, distributed):
                    raise FloatingPointError('Non-finite objective on at least one rank')
                scaler.scale(loss * fraction).backward()
            for key, value in values.items():
                logs[key] = logs.get(key, 0.) + float(value) * fraction
        scaler.unscale_(optimizer)
        flags = [torch.isfinite(p.grad).all() for p in parameters if p.grad is not None]
        valid = bool(flags) and bool(torch.stack(flags).all())
        if all_finite(valid, lr.device, distributed):
            if on_gradients is not None:
                on_gradients(parameters)
            scaler.step(optimizer)
            scaler.update()
            return logs
        if not scaler.is_enabled() or attempt == 8:
            raise FloatingPointError('Non-finite distributed gradients after retry limit or without AMP')
        state = scaler.state_dict()
        previous = state['scale']
        state['scale'] *= state['backoff_factor']
        state['_growth_tracker'] = 0
        scaler.update(new_scale=state['scale'])
        scaler.load_state_dict(state)
        if on_overflow:
            on_overflow(dict(attempt=attempt + 1, previous_scale=previous, new_scale=state['scale']))


def mean_logs(logs, device, world):
    values = torch.tensor(list(logs.values()), dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(values)
    return {key: value / world for key, value in zip(logs, values.tolist())}


def cpu_state(task):
    return {key: value.detach().cpu().clone() for key, value in task.train_state().items()}


def validation(task, pairs, device, rank, world, seed=0):
    subset = PairView(pairs, rank, world)
    if task.variant in FAMILIES:
        from families.runtime import evaluate
        rows, _ = evaluate(task, subset, device, task.config, seed)
    else:
        from sr.engine import evaluate_pairs
        rows, _ = evaluate_pairs(task, subset, device, task.config['evaluation'])
    gathered = [None] * world
    if world > 1:
        dist.all_gather_object(gathered, rows)
        rows = [row for part in gathered for row in part]
    assert len(rows) == len({r['id'] for r in rows}) == len(pairs)
    assert {r['id'] for r in rows} == {r['id'] for r in pairs.samples}
    rows.sort(key=lambda r: r['id'])
    result = dict(image_count=len(rows), **{key: statistics.mean(r[key] for r in rows)
                    for key in ('psnr_rgb_db', 'ssim_rgb')})
    if task.variant in FAMILIES:
        result['sampling_seed'] = seed
        result['forward_ms'] = statistics.mean(r['forward_ms'] for r in rows)
    return rows, result
