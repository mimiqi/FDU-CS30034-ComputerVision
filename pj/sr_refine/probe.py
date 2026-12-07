"""Verify original-source prediction parity and real CUDA forward/backward."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess

import torch

from sr.data import PairedImages, TrainingPatches
from sr.model import parameter_count
from sr.utils import seed_everything
from .common import check_identity, record
from .models import build, initialize


def cpu(experiment):
    plan = check_identity(experiment)
    results = {}
    for family, info in plan['parents'].items():
        output = experiment / 'probes' / (family + '_original_prediction.pt')
        script = ('import torch; from sr.model import load_model; '
                  'torch.set_num_threads(2); torch.manual_seed(71); '
                  'x=torch.rand(1,3,17,19); '
                  f'm,c=load_model({info["path"]!r},torch.device("cpu")); '
                  f'torch.save(dict(x=x,y=m(x).detach()),{str(output)!r})')
        subprocess.run([plan['python'], '-B', '-c', script], cwd=info['source'],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
                                OPENBLAS_NUM_THREADS='2'), check=True)
        reference = torch.load(output, weights_only=True)
        parent = torch.load(info['path'], weights_only=True, map_location='cpu')
        conditions = ('base', 'mean', 'global', 'spatial') if family == 'edsr' else ('imdn_global', 'imdn_local')
        results[family] = {}
        for condition in conditions:
            cfg = json.loads(json.dumps(parent['config']['model']))
            if condition == 'imdn_local':
                cfg.update(cca_scope='local', cca_window=63)
            model = initialize(cfg, condition if family == 'edsr' else 'imdn', parent, plan['module_seed'])
            with torch.inference_mode():
                prediction = model(reference['x'])
            delta = (prediction - reference['y']).abs().max().item()
            if delta != 0:
                raise ValueError(f'Original source prediction mismatch: {family}/{condition} {delta}')
            results[family][condition] = dict(max_abs_difference=delta, parameters=parameter_count(model),
                scope='17x19 CPU prediction parity; local63 covers the entire probe input')
    record(experiment / 'probes/cpu_identity.json', dict(status='passed', results=results))
    print(results, flush=True)


def gpu(experiment, lane_name):
    from .hpc import LEASES, preflight
    plan = check_identity(experiment)
    lane = plan['lanes'][lane_name]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != lane['gpu']:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to the selected UUID')
    with (LEASES / ('gpu_' + lane['gpu'] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = preflight(lane)
        seed_everything(43)
        torch.set_num_threads(2)
        pairs = PairedImages(plan['manifest'], 'train', plan['data_root'], cache_images=2)
        patches = TrainingPatches(pairs, 64, 8, 43)
        lr = torch.stack([patches[i][0] for i in range(8)]).cuda()
        hr = torch.stack([patches[i][1] for i in range(8)]).cuda()
        results = {}
        for family in ('edsr', 'imdn'):
            parent = torch.load(plan['parents'][family]['path'], map_location='cpu', weights_only=True)
            conditions = ('base', 'mean', 'global', 'spatial') if family == 'edsr' else ('imdn_global', 'imdn_local')
            for condition in conditions:
                cfg = json.loads(json.dumps(parent['config']['model']))
                if condition == 'imdn_local':
                    cfg.update(cca_scope='local', cca_window=63)
                model = initialize(cfg, condition if family == 'edsr' else 'imdn', parent, plan['module_seed']).cuda()
                optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
                losses = []
                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(lr)
                    loss = torch.nn.functional.l1_loss(prediction, hr)
                    loss.backward()
                    if not loss.isfinite() or not all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None):
                        raise FloatingPointError('CUDA smoke gradients/loss are nonfinite')
                    optimizer.step()
                    losses.append(loss.item())
                # Full-image inference exercises local63 on a genuine large spatial map.
                with torch.inference_mode():
                    full_lr, _, sample_id = pairs[0]
                    full = model.eval()(full_lr[None].cuda())
                    if full.shape[-2:] != (full_lr.shape[-2] * 2, full_lr.shape[-1] * 2) or not full.isfinite().all():
                        raise ValueError('Invalid full-image CUDA output')
                results[condition] = dict(losses=losses, full_image_id=sample_id,
                    shape=list(full.shape), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
                del model, optimizer, prediction, full, loss
                torch.cuda.empty_cache()
                print(condition, results[condition], flush=True)
        record(experiment / 'probes/gpu_smoke.json', dict(status='passed', preflight=initial,
            deterministic=torch.are_deterministic_algorithms_enabled(), results=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--kind', choices=('cpu', 'gpu'), required=True)
    parser.add_argument('--lane', default='0')
    args = parser.parse_args()
    os.umask(0o007)
    (cpu(args.experiment) if args.kind == 'cpu' else gpu(args.experiment, args.lane))
