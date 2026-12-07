"""Verify declared initializations and real CUDA batches before joint training."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch


def main(experiment, device):
    os.umask(0o007)
    sys.path.insert(0, str(experiment / 'source'))
    from sr.data import PairedImages, TrainingPatches
    from sr.utils import seed_everything, file_hash
    from sr_refine.common import check_identity, record
    from sr_refine.models import initialize
    from sr_refine.diagnostics import ModuleDiagnostics
    seed_everything(71)
    plan = check_identity(experiment)
    if device == 'cpu':
        results = []
        for seed in (42, 7, 2026):
            group = [t for t in plan['tasks'] if t['seed'] == seed]
            parent = torch.load(group[0]['parent']['path'], map_location='cpu', weights_only=True)
            assert file_hash(group[0]['parent']['path']) == group[0]['parent']['sha256'] and parent['step'] == 0
            x = torch.rand(1, 3, 17, 19)
            wide = []
            for task in group:
                cfg = json.loads((experiment / 'configs' / (task['name'] + '.json')).read_text())
                model = initialize(cfg['model'], task['variant'], parent, task['module_seed'])
                for key, value in parent['model'].items(): assert torch.equal(value, model.state_dict()[key])
                if cfg['model']['fusion_context_dilation'] == 2: wide.append(model(x))
                else:
                    original_cfg = dict(cfg['model'], fusion_project_bias=True)
                    original = initialize(original_cfg, task['variant'], parent, task['module_seed'])
                    assert torch.equal(original(x), model(x))
            assert torch.equal(wide[0], wide[1]) and torch.equal(wide[1], wide[2])
            results.append(dict(seed=seed, backbone_matches_untrained_parent=True, wide_initial_predictions_identical=True,
                                bias_removal_initial_prediction_identical=True))
        record(experiment / 'probes/initialization.json', dict(status='passed', source_sha256=plan['source_sha256'], seeds=results))
        print('Three common random starts and all12initialization contracts passed', flush=True)
        return
    lane = plan['lanes']['cell3']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == lane['gpu']
    spec = importlib.util.spec_from_file_location('adapter', lane['controller'])
    adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
    lease = Path('/inspurfs/group/mayuexin/chenlx/CGproj/outputs/xiangfeng/realsr_v3_x2_large_20261202/status') / ('gpu_' + lane['gpu'] + '.lock')
    with lease.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record(experiment / 'probes/smoke_preflight.json', adapter.preflight(lane))
        pairs = PairedImages(plan['manifest'], 'train', plan['data_root'], verify_hashes=False)
        patches = TrainingPatches(pairs, 64, 8, 42)
        batch = [patches[i] for i in range(8)]
        lr = torch.stack([p[0] for p in batch]).cuda(); hr = torch.stack([p[1] for p in batch]).cuda()
        validation = PairedImages(plan['manifest'], 'val', plan['data_root'], verify_hashes=False)
        largest = max(range(len(validation)), key=lambda i: validation.samples[i]['lr_size'][0] * validation.samples[i]['lr_size'][1])
        full = validation[largest][0][None].cuda()
        results = []
        for task in [t for t in plan['tasks'] if t['seed'] == 42]:
            cfg = json.loads((experiment / 'configs' / (task['name'] + '.json')).read_text())
            parent = torch.load(task['parent']['path'], map_location='cpu', weights_only=True)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model = initialize(cfg['model'], task['variant'], parent, task['module_seed']).cuda()
            diagnostic = ModuleDiagnostics(model)
            loss = (model(lr) - hr).abs().mean(); loss.backward()
            stats = diagnostic.finish(1)
            assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
            for row in stats:
                assert row['project_bias_rms'] == 0
                for component in ['reduce', 'local', 'context', 'project']:
                    assert row['grad_' + component + '_rms'] > 0
                if row['kind'] != 'mean': assert row['grad_gate_rms'] > 0
            with torch.inference_mode(): prediction = model.eval()(full)
            assert torch.isfinite(prediction).all() and prediction.shape[-2:] == (2 * full.shape[-2], 2 * full.shape[-1])
            results.append(dict(condition=task['condition'], loss=float(loss), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, gradients=stats))
            del model, prediction, loss
        record(experiment / 'probes/joint_gpu_smoke.json', dict(status='passed', source_sha256=plan['source_sha256'],
            batch_size=8, maximum_validation_id=validation.samples[largest]['id'], conditions=results))
        print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    torch.set_num_threads(2)
    args = parser.parse_args()
    main(args.experiment.resolve(), args.device)
