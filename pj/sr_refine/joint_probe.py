"""Check independent starts, active gradients and maximum-frame CUDA execution."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import torch

from sr.data import PairedImages, TrainingPatches
from sr.model import build_model, load_pretrained, parameter_count
from sr.utils import file_hash, seed_everything
from .common import check_identity, code_hash, record
from .diagnostics import ModuleDiagnostics
from .hpc import LEASES, preflight
from .models import initialize


def validate_starts(experiment):
    plan = check_identity(experiment)
    torch.set_num_threads(2)
    results = []
    for seed in (42, 7, 2026):
        family = [t for t in plan['tasks'] if t['family'] == 'edsr' and t['seed'] == seed]
        parent = torch.load(family[0]['parent']['path'], map_location='cpu', weights_only=True)
        model_cfg = json.loads((experiment / 'configs' / (family[0]['name'] + '.json')).read_text())['model']
        models = {t['variant']: initialize(model_cfg, t['variant'], parent, t['module_seed']) for t in family}
        if len({t['parent']['sha256'] for t in family}) != 1 or family[0]['parent']['step'] != 0:
            raise ValueError('Scratch starts must be common untrained backbones')
        for model in models.values():
            for key, value in parent['model'].items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        torch.manual_seed(71)
        x = torch.rand(1, 3, 17, 19)
        with torch.inference_mode():
            predictions = {name: model(x) for name, model in models.items()}
            for name in ('global', 'spatial'):
                torch.testing.assert_close(predictions['mean'], predictions[name], atol=0, rtol=0)
            correction = float((predictions['mean'] - predictions['base']).abs().max())
            if correction <= 0:
                raise ValueError('New branch unexpectedly has zero initial effect')
        results.append(dict(seed=seed, random_parent_sha256=family[0]['parent']['sha256'],
            backbone_equal=True, mean_global_spatial_equal=True, max_output_change_vs_base=correction))
    official = plan['parents']['imdn']
    state = torch.load(official['path'], map_location='cpu', weights_only=True)
    model = build_model(state['config']['model'], 'imdn')
    load_pretrained(model, official['official']['path'])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(state['model'][key], value, rtol=0, atol=0)
    if official['sha256'] == plan['parents']['imdn_screen']['sha256']:
        raise ValueError('Screening and training initialization must be separate')
    record(experiment / 'probes/joint_initialization.json', dict(status='passed',
        source_sha256=code_hash(), scratch_checks=results, imdn_official_tensor_match=True))
    print(results, flush=True)


def gpu(experiment, lane_name):
    plan = check_identity(experiment)
    lane = plan['lanes'][lane_name]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != lane['gpu']:
        raise ValueError('Restrict CUDA to the selected UUID')
    with (LEASES / ('gpu_' + lane['gpu'] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = preflight(lane)
        seed_everything(42)
        torch.set_num_threads(2)
        train = PairedImages(plan['manifest'], 'train', plan['data_root'], cache_images=8)
        validation = PairedImages(plan['manifest'], 'val', plan['data_root'], cache_images=1)
        patches = TrainingPatches(train, 64, 8, 42)
        lr = torch.stack([patches[i][0] for i in range(8)]).cuda()
        hr = torch.stack([patches[i][1] for i in range(8)]).cuda()
        maximum = max(range(len(validation)), key=lambda i: validation.samples[i]['lr_size'][0] * validation.samples[i]['lr_size'][1])
        full_lr, _, sample_id = validation[maximum]
        cases = []
        for task in (t for t in plan['tasks'] if t['family'] == 'edsr' and t['seed'] == 42):
            cfg = json.loads((experiment / 'configs' / (task['name'] + '.json')).read_text())
            cases.append((task['condition'], cfg, task['variant'], task['parent'], task['module_seed']))
        cfg = json.loads((experiment / 'config_templates/imdn_imdn_global_seed42.json').read_text())
        cases.append(('imdn_global', cfg, 'imdn', plan['parents']['imdn'], 100042))
        for control in (c for c in plan['controls'] if c.get('window')):
            cfg = json.loads((experiment / 'config_templates/imdn_imdn_global_seed42.json').read_text())
            cfg['model'].update(cca_scope='local', cca_window=control['window'], cca_blocks=control['blocks'])
            cases.append((control['name'], cfg, 'imdn', plan['parents']['imdn'], 100042))
        results = []
        for name, cfg, variant, parent_info, module_seed in cases:
            parent = torch.load(parent_info['path'], map_location='cpu', weights_only=True)
            model = initialize(cfg['model'], variant, parent, module_seed).cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            torch.cuda.reset_peak_memory_stats()
            first_diagnostics, losses = [], []
            for step in range(3):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                diagnostics = ModuleDiagnostics(model) if step == 0 else None
                prediction = model(lr)
                loss = torch.nn.functional.l1_loss(prediction, hr)
                loss.backward()
                if not loss.isfinite() or not all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError('CUDA loss/gradient invalid')
                if diagnostics:
                    first_diagnostics = diagnostics.finish(1)
                    if variant in ('mean', 'global', 'spatial'):
                        for row in first_diagnostics:
                            for component in ('reduce', 'local', 'context', 'project') + (('gate',) if variant != 'mean' else ()):
                                if row['grad_' + component + '_rms'] <= 0:
                                    raise ValueError('New module has no first-step gradient')
                            if row['correction_ratio'] <= 0:
                                raise ValueError('New module has no initial correction')
                optimizer.step()
                losses.append(loss.item())
            with torch.inference_mode():
                output = model.eval()(full_lr[None].cuda())
                if not output.isfinite().all() or output.shape[-2:] != (full_lr.shape[-2] * 2, full_lr.shape[-1] * 2):
                    raise ValueError('Maximum-frame inference invalid')
            result = dict(name=name, parameters=parameter_count(model), losses=losses,
                diagnostics=first_diagnostics, maximum_val_id=sample_id, full_shape=list(output.shape),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
            results.append(result)
            print(name, losses, result['peak_allocated_mib'], flush=True)
            del model, optimizer, parent, prediction, loss, output
            torch.cuda.empty_cache()
        record(experiment / 'probes/joint_gpu_smoke.json', dict(status='passed', source_sha256=code_hash(),
            preflight=before, results=results, deterministic=torch.are_deterministic_algorithms_enabled()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--kind', choices=('cpu', 'gpu'), required=True)
    parser.add_argument('--lane', default='edsr_base')
    args = parser.parse_args()
    os.umask(0o007)
    validate_starts(args.experiment) if args.kind == 'cpu' else gpu(args.experiment, args.lane)
